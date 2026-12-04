"""Deutsches VSR-Training auf Basis der Repo-Modelle.

Anders als ``train.py`` im Repo braucht das hier kein wandb und kein DDP:
ein Prozess, eine GPU (oder CPU), Checkpoints pro Epoche. Der Encoder wird aus
einem englischen Checkpoint uebernommen (Transfer), der Decoder ist neu und
deutsch -- er muss ohnehin neu gelernt werden, weil sich das Vokabular
unterscheidet (5049 englische vs. 4002 deutsche Klassen).

    python -m enhance.de_train --labels data/labels/train.csv --root data \\
        --val-labels data/labels/val.csv --epochs 20 --exp-dir exp/de_v1
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
from lightning import get_beam_search_decoder

from .de_dataset import GermanVSRDataset, batch_by_frames, collate, scan_lengths
from .de_text import TextTransformDe
from .score import score_pair

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_transfer_weights(model: torch.nn.Module, ckpt_path: Path) -> tuple[int, int]:
    """Nur Encoder/Frontend aus einem (englischen) Checkpoint uebernehmen."""
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    own = model.state_dict()
    transfer = {}
    for key, value in state.items():
        if not key.startswith(("frontend.", "proj_encoder.", "encoder.")):
            continue
        if key in own and own[key].shape == value.shape:
            transfer[key] = value
    missing = [k for k in own if k not in transfer and k.startswith(("frontend.", "proj_encoder.", "encoder."))]
    model.load_state_dict(transfer, strict=False)
    return len(transfer), len(missing)


@torch.inference_mode()
def decode_batch(model, beam, text_tf: TextTransformDe, inputs: torch.Tensor) -> list[str]:
    feat = model.frontend(inputs)
    feat = model.proj_encoder(feat)
    enc, _ = model.encoder(feat, None)
    out = []
    for i in range(enc.size(0)):
        nbest = beam(enc[i])
        best = nbest[0].asdict()
        ids = torch.tensor([int(t) for t in best["yseq"][1:]])
        out.append(text_tf.post_process(ids))
    return out


def evaluate(model, beam, text_tf, dataset, device, max_items: int = 24) -> dict:
    model.eval()
    refs, hyps = [], []
    for i in range(min(len(dataset), max_items)):
        item = dataset[i]
        try:
            hyp = decode_batch(model, beam, text_tf, item["input"].unsqueeze(0).to(device))[0]
        except (torch.cuda.OutOfMemoryError, RuntimeError):
            torch.cuda.empty_cache()
            continue
        ref = text_tf.post_process(item["target"])
        refs.append(ref)
        hyps.append(hyp)
    rows = [score_pair(r, h) for r, h in zip(refs, hyps)]
    total_ref = sum(r["ref_words"] or 0 for r in rows)
    edits = sum((r["subs"] or 0) + (r["ins"] or 0) + (r["dels"] or 0) for r in rows)
    wer = (edits / total_ref) if total_ref else None
    return {
        "wer": round(wer, 4) if wer is not None else None,
        "n": len(rows),
        "samples": [{"ref": r, "hyp": h} for r, h in zip(refs[:5], hyps[:5])],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--val-labels", type=Path, default=None)
    ap.add_argument("--ckpt-init", type=Path, default=REPO_ROOT / "models/vsr_trlrs3vox2_base.pth")
    ap.add_argument("--exp-dir", type=Path, default=REPO_ROOT / "exp/de_v1")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-max-frames", type=int, default=800)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--ctc-weight", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--unfreeze-encoder-layers", type=int, default=0,
                    help="die letzten N Encoder-Schichten mittrainieren (0 = alle eingefroren); "
                         "loest das Generalisierungsproblem, braucht mehr VRAM")
    ap.add_argument("--freeze-encoder", action="store_true", default=True,
                    help="Encoder einfrieren: spart massiv VRAM (8-GB-Karten)")
    ap.add_argument("--no-freeze-encoder", dest="freeze_encoder", action="store_false")
    ap.add_argument("--amp", action="store_true", default=True, help="Mixed Precision (fp16)")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit-batches", type=int, default=0, help="0 = alles (Smoke-Test)")
    ap.add_argument("--eval-items", type=int, default=24)
    ap.add_argument("--max-clip-frames", type=int, default=300,
                    help="laengste erlaubte Aeusserung in Frames (12 s)")
    ap.add_argument("--grad-accum", type=int, default=4,
                    help="Gradient Accumulation: gleicher effektiver Batch, weniger VRAM")
    ap.add_argument("--eval-every", type=int, default=2,
                    help="Validierung nur alle N Epochen (spart VRAM-Spitzen)")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallele Ladeprozesse: Clips werden per ffmpeg dekodiert")
    ap.add_argument("--resume", type=Path, default=None,
                    help="Checkpoint, von dem aus weitertrainiert wird")
    args = ap.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    print(f"Geraet: {device}")

    text_tf = TextTransformDe()
    print(f"Deutsches Vokabular: {text_tf.vocab_size} Klassen")

    model = E2E(text_tf.vocab_size, "video", ctc_weight=args.ctc_weight)
    if args.ckpt_init and args.ckpt_init.exists():
        loaded, missing = load_transfer_weights(model, args.ckpt_init)
        print(f"Transfer: {loaded} Tensoren aus {args.ckpt_init.name} uebernommen, {missing} Encoder-Tensoren fehlen")
    if args.resume and args.resume.exists():
        state = torch.load(str(args.resume), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"Fortsetzen von {args.resume}")

    if args.freeze_encoder:
        frozen = 0
        for name, param in model.named_parameters():
            if name.startswith(("frontend.", "proj_encoder.", "encoder.")):
                param.requires_grad_(False)
                frozen += param.numel()
        print(f"Encoder eingefroren: {frozen/1e6:.0f} Mio. Parameter")

        # Optional die letzten N Encoder-Schichten auftauen: der eingefrorene
        # englische Encoder traegt deutsche Viseme nicht, deshalb lernt das
        # Modell sonst nur die Sprachverteilung.
        if args.unfreeze_encoder_layers > 0:
            for param in model.proj_encoder.parameters():
                param.requires_grad_(True)
            layers = list(getattr(model.encoder, "encoders", []))
            if not layers:
                raise SystemExit("Encoder hat kein 'encoders'-Modul -- Namenspruefung noetig")
            for layer in layers[-args.unfreeze_encoder_layers:]:
                for param in layer.parameters():
                    param.requires_grad_(True)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            print(f"Aufgetaut: letzte {args.unfreeze_encoder_layers} Encoder-Schichten + Projektor "
                  f"-> {trainable/1e6:.0f} von {total/1e6:.0f} Mio. Parametern trainierbar")
    model.to(device)
    amp_enabled = bool(args.amp) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    beam = get_beam_search_decoder(model, text_tf.token_list) if args.eval_items else None

    train_ds = GermanVSRDataset(args.labels, args.root, subset="train",
                                max_frames_per_clip=args.max_clip_frames)
    lengths = scan_lengths(args.labels)
    print(f"Trainingsclips: {len(train_ds)}")
    batches = batch_by_frames(train_ds, lengths, args.batch_max_frames, shuffle=True)
    print(f"Batches pro Epoche: {len(batches)}")

    # Sequenzielles Laden war der Flaschenhals: die GPU lief auf 6 %.
    # Mit mehreren Workern wird pro Batch parallel dekodiert.
    from torch.utils.data import DataLoader

    loader_kwargs = dict(
        batch_sampler=batches,
        collate_fn=collate,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    if args.workers > 0:
        loader_kwargs.update(prefetch_factor=4, persistent_workers=True)
    train_loader = DataLoader(train_ds, **loader_kwargs)

    val_ds = None
    if args.val_labels and args.val_labels.exists():
        val_ds = GermanVSRDataset(args.val_labels, args.root, subset="test",
                                  max_frames_per_clip=args.max_clip_frames)
        print(f"Validierungsclips: {len(val_ds)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    total_steps = max(1, len(batches) * args.epochs)
    warmup_steps = max(1, len(batches) * args.warmup_epochs)

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    args.exp_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    global_step = 0
    best_wer = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = {"loss": 0.0, "ctc": 0.0, "att": 0.0, "acc": 0.0, "n": 0}
        skipped = 0
        epoch_batches = batches[: args.limit_batches] if args.limit_batches else batches
        for bi, batch in enumerate(train_loader, start=1):
            if args.limit_batches and bi > args.limit_batches:
                break
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_at(global_step)

            # Auch das Kopieren auf die GPU kann scheitern (Fremdprozesse,
            # Fragmentierung) und gehoert deshalb in den Schutzblock.
            try:
                inputs = batch["inputs"].to(device, non_blocking=True)
                labels_t = batch["targets"].to(device, non_blocking=True)
                in_lens = batch["input_lengths"]
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    loss, loss_ctc, loss_att, acc = model(inputs, in_lens, labels_t)
                loss = loss / args.grad_accum
                scaler.scale(loss).backward()
                if (bi % args.grad_accum) == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)
            except torch.cuda.OutOfMemoryError:
                # Batch ueberspringen und den Speicherhaushalt verkleinern.
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if skipped % 3 == 0:
                    args.batch_max_frames = max(60, int(args.batch_max_frames * 0.75))
                    print(f"  VRAM knapp -> Batch-Frames auf {args.batch_max_frames} reduziert")
                print(f"  Batch {bi} uebersprungen (VRAM), insgesamt {skipped}")
                continue
            global_step += 1

            running["loss"] += float(loss)
            running["ctc"] += float(loss_ctc)
            running["att"] += float(loss_att)
            running["acc"] += float(acc)
            running["n"] += 1
            if bi % 20 == 0:
                n = running["n"]
                print(f"  e{epoch} {bi}/{len(epoch_batches)} loss={running['loss']/n:.4f} "
                      f"ctc={running['ctc']/n:.4f} att={running['att']/n:.4f} acc={running['acc']/n:.3f}")

        n = max(running["n"], 1)
        entry = {
            "epoch": epoch,
            "loss": round(running["loss"] / n, 4),
            "loss_ctc": round(running["ctc"] / n, 4),
            "loss_att": round(running["att"] / n, 4),
            "acc": round(running["acc"] / n, 4),
            "seconds": round(time.time() - t0, 1),
            "skipped_oom": skipped,
        }
        if val_ds and beam and (epoch % args.eval_every == 0 or epoch == args.epochs):
            try:
                ev = evaluate(model, beam, text_tf, val_ds, device, args.eval_items)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                print(f"  Validierung uebersprungen: {type(exc).__name__}")
                torch.cuda.empty_cache()
                ev = {"wer": None, "samples": []}
            entry["val_wer"] = ev["wer"]
            entry["val_samples"] = ev["samples"]
            if ev["wer"] is not None and ev["wer"] < best_wer:
                best_wer = ev["wer"]
                torch.save(model.state_dict(), args.exp_dir / "best.pth")
        torch.save(model.state_dict(), args.exp_dir / "last.pth")
        history.append(entry)
        (args.exp_dir / "history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf8")
        print(f"Epoche {epoch}: {json.dumps(entry, ensure_ascii=False)}")

    print(f"Fertig. Checkpoints in {args.exp_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
