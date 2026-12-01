# Enhance-Pipeline: Daten-Flywheel für besseres Lippenlesen

Ziel: Die VSR-Engine (visual speech recognition) so verbessern, dass Deutsch und
Englisch irgendwann **allein aus Lippenbewegungen** gut transkribiert werden.

Der Trick ist die Rückkopplung: Wir nehmen echte Sprache **mit Ton** auf, holen
uns per starker ASR (Whisper) die Wahrheit, lassen die VSR-Engine **ohne Ton**
dieselben Clips lesen und messen den Unterschied. Jede Äußerung ist damit ein
gelabeltes Trainingsbeispiel, und die WER sagt uns, wo das Modell versagt.

```
 capture.sh        ingest                    vsr                  score
┌───────────┐   ┌──────────────┐   ┌──────────────────┐   ┌──────────────┐
│ Webcam    │   │ Whisper-ASR  │   │ auto_avsr (video │   │ WER/CER pro  │
│ + Mikro   │──▶│ → Segmente   │──▶│ only), Beam-     │──▶│ Utterance +  │
│ → raw.mkv │   │ → Clips+Text │   │ Search           │   │ Report       │
└───────────┘   └──────────────┘   └──────────────────┘   └──────────────┘
                        │                                        │
                        └──────────▶ data/corpus.jsonl ◀─────────┘
                                    (Trainingskorpus)
```

## Installation

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements-enhance.txt
```

Modellgewichte (nicht im Repo, ~1 GB pro Checkpoint) liegen in `models/`:

| Checkpoint                            | Training      | WER (LRS3) |
|---------------------------------------|---------------|-----------:|
| `vsr_trlrs3vox2_base.pth`             | LRS3 + Vox2   | 24.6 %     |
| `vsr_trlrs2lrs3vox2avsp_base.pth`     | 3291 h        | 20.3 %     |

Download z. B. mit `uv tool run --from gdown gdown <drive-id> -O models/<name>.pth`
(IDs stehen im README-Modell-Zoo des Hauptrepos).

## Benutzung

Alle Befehle aus dem Repo-Wurzelverzeichnis, `PYTHONPATH=pipeline` gesetzt
(oder `cd pipeline`).

```bash
# 1. Aufnahme (25 fps Video + Audio, synchron)
./pipeline/capture.sh 2026-12-01_de_01 60 /dev/video0

# 2. Ground Truth + Clips
PYTHONPATH=pipeline .venv/bin/python -m enhance.cli ingest \
    --session 2026-12-01_de_01 --lang de --model large-v3

# 3. Lippenlesen ohne Ton
PYTHONPATH=pipeline .venv/bin/python -m enhance.cli vsr \
    --session 2026-12-01_de_01 --ckpt models/vsr_trlrs3vox2_base.pth

# 4. Auswertung
PYTHONPATH=pipeline .venv/bin/python -m enhance.cli score --session 2026-12-01_de_01
# -> data/sessions/<id>/report.md
```

`all` führt 2–4 in einem Rutsch aus.

Ergebnis pro Session:

```
data/sessions/<id>/
  raw.mkv          Rohaufnahme
  audio16k.wav     16 kHz mono (ASR-Eingabe)
  utt/0001.mp4     geschnittene Äußerung, 25 fps
  utt/0001.wav     zugehöriges Audio
  manifest.jsonl   ref, hyp, WER, CER, Dauer, Konfidenz
  report.md        WER-Tabelle + Aggregat
data/corpus.jsonl  alle Äußerungen über alle Sessions
```

## Wichtige technische Fakten

* **Vokabular:** Die released Modelle haben `odim = 5049`, also
  `len(token_list) = 5049` = `<blank>` + 5047 Units + `<eos>`.
  `spm/unigram/unigram5000_units.txt` (MD5 `e652da86…`) ist das dazugehörige
  Asset und **darf nicht** aus dem `.model` neu erzeugt werden (das `.model`
  hat nur 5000 Pieces). Prüfen mit:
  `python -m enhance.cli check-vocab`
* **Großschreibung:** Das LRS3-SPM ist auf Großbuchstaben trainiert
  (`▁THE`). Englische Transkripte müssen vor dem Tokenisieren
  `upper()` bekommen, sonst landet fast alles auf `<unk>`.
* **Audio ist nur Trainingssignal.** Für die VSR-Inferenz wird der Ton nicht
  benutzt – genau das ist der Punkt der Übung.
* **Mund-Crop:** Passiert im VSR-Loader (MediaPipe/RetinaFace) auf 96×96,
  danach `CenterCrop(88)` und Normalisierung – identisch zur
  Datensatz-Preparation des Repos.

## Grenzen und nächste Schritte

* Die released Modelle sind **englisch** (LRS3-SPM, englischer Decoder).
  Für Deutsch braucht es ein eigenes SentencePiece-Modell (deutscher Text)
  und einen neu trainierten Decoder; die Encoder-Gewichte sind als
  Transfer-Startpunkt nutzbar.
* LRS3 hat 438 h Trainingsdaten. Für brauchbares deutsches Lippenlesen ist
  die Größenordnung 10–100 h realistisch – die Pipeline ist darauf ausgelegt,
  den Korpus schrittweise wachsen zu lassen.
* Lokal steht eine RTX 4060 Max-Q (8 GB) bereit: gut für Inferenz und
  LoRA-/Teil-Fine-Tuning, knapp für Volltraining des 250-Mio-Parameter-Modells.

## Roadmap

1. **Daten-Flywheel** (dieser Ordner) – Aufnahme, ASR-Label, VSR-Eval, Korpus.
2. **Aktives Lernen** – nach WER sortieren, schwierige Fälle priorisieren.
3. **Deutsch** – deutsches SPM + Decoder, Transfer vom englischen Encoder.
4. **Evaluation** – fixes Held-out-Set DE/EN, Regressionstest bei jedem Modell.
