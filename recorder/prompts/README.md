# Aufnahme-Sets für den deutschen Korpus

Jede Datei ist eine Aufnahme-Runde. Eine Zeile = ein Satz, den du vorliest.
Zeilen mit `#` sind Kommentare und werden von der App ignoriert.

| Datei | Inhalt | Sätze | Sprechzeit |
|---|---|---:|---:|
| `de/01_kern.txt` | häufigste Funktionswörter, Alltagssätze | 32 | ~3 min |
| `de/02_alltag.txt` | Verben und Nomen des Alltags | 30 | ~3 min |
| `de/03_zahlen_zeit.txt` | Zahlen, Uhrzeiten, Preise, Adressen | 25 | ~2,5 min |
| `de/04_viseme.txt` | visemisch schwierige Paare (p/b/m, f/w, s/sch, t/d, k/g, n/l, ü/ö) | 25 | ~3 min |
| `de/05_lang.txt` | lange Sätze mit Kontext (Homophenen-Auflösung) | 16 | ~3 min |
| `de/06_frei.txt` | **frei sprechen** statt vorlesen | 16 | ~8 min |
| `en/en_control.txt` | englisches Kontrollset (Modell existiert bereits) | 20 | ~3 min |
| `de/all.txt` | 01–05 zusammengeführt, 128 Sätze | 128 | ~14 min |

## Gemessene Wortabdeckung von `de/all.txt`

Gegen 151 Mio. Tokens deutscher Untertitel (gesprochene Sprache):

| Range | abgedeckt | Anteil an aller Sprache |
|---|---:|---:|
| Top 100 Wörter | 83 % | 48,0 % |
| Top 300 Wörter | 51 % | 53,5 % |
| Top 1000 Wörter | 28 % | 56,2 % |

## So nimmst du auf

```bash
cd /home/lo/tmp/auto_avsr_enhanced/recorder
LIPREC_AUDIO="pci-0000_00_1f.3" ./target/release/liprec
```

- `Space` startet die Aufnahme, `N` schließt den Satz ab, `Space` beendet die Session.
- Eine Session sollte **nicht länger als ~10 Minuten** sein (danach neu starten) –
  so bleibt ein Ausfall überschaubar und die Dateien bleiben handlich.
- Für `06_frei.txt`: Prompt lesen, **20–40 Sekunden frei sprechen**, dann `N`.
  Das Label kommt hier aus der ASR, nicht aus dem Prompt.
- Andere Runde laden: `LIPREC_PROMPTS=prompts/de/03_zahlen_zeit.txt ./target/release/liprec`

## Aufnahme-Qualität (wichtig für die Labels)

- Gesicht etwa **halb so hoch wie das Bild** – nicht kleiner.
- Licht **von vorn**, keine Fensterfront im Rücken.
- Mund frei, nicht von Hand oder Mikrofonarm verdeckt.
- Normal schnell sprechen, Pausen sind in Ordnung; nicht künstlich deutlich.

## Reihenfolge für den ersten Durchgang

1. `en_control.txt` – 20 Sätze, ~3 min. Sofort messbarer WER, prüft Kamera/Licht.
2. `01_kern.txt` und `02_alltag.txt` – die Grundlage (~6 min).
3. `03_zahlen_zeit.txt` und `04_viseme.txt` – die harten Fälle (~5 min).
4. `05_lang.txt` – Kontext (~3 min).
5. `06_frei.txt` – natürliche Sprache (~8 min).
