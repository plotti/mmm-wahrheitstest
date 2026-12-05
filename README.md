# MMM-Wahrheitstest

**Findet ein Marketing Mix Modell die Wahrheit, wenn man sie kennt?**

Live-Seite mit allen Grafiken: **https://plotti.github.io/mmm-wahrheitstest/**  
Blogbeitrag dazu: https://www.datapeople.ch/blog/2026-12-05-mmm-wahrheitstest/

Wir erzeugen Wochendaten nach einer bekannten Formel (Grundrauschen, Saison, fünf Werbekanäle mit Nachwirkung
und Sättigung, Zufall), geben sie einem Marketing Mix Modell, ohne ihm die Formel zu verraten, und vergleichen,
was es über jeden Kanal herausfindet. Dasselbe Jahresbudget wird unterschiedlich geplant: gleichbleibend,
zufällig verschoben, gegenläufig verschoben, oder mit kurzen, geplanten Pausen. Jede Variante läuft 40 Mal
mit neuem Zufall.

> *English summary:* A simulation study with a known ground truth. Always-on channels with constant budgets cannot
> be measured by a marketing mix model, however good the fit looks (R² 0.86, ~540 % ROI error). A single 4-week
> pause per channel and year, staggered across channels, brings the error down to ~45 % with the right sign in
> 99 % of runs, at ~2 % of the media effect as test cost.

## Ergebnisse

| Budgetplan (2 Jahre Daten) | typischer Fehler der Kanal-Rendite | Vorzeichen richtig | Testkosten |
|---|---|---|---|
| gleichbleibend | 543 % | 56 % | – |
| ±20 % zufällig verschoben | 117 % | 64 % | 0.2 % |
| ±50 % zufällig verschoben | 62 % | 83 % | 1.4 % |
| **4 Wochen Pause pro Kanal und Jahr, versetzt** | **45 %** | **99 %** | **2.2 %** |
| 6 Wochen Pause pro Kanal und Jahr | 37 % | 99 % | 3.7 % |

Gemessen an den drei Always-on-Kanälen (Social, SEA, Display). TV und OOH laufen in Flights und werden in allen
Plänen auf etwa 30–35 % genau erkannt.

Weitere Befunde (alle auf der Live-Seite mit Grafiken):

- **Die Länge der Pause zählt, nicht die Häufigkeit.** 1 Woche bringt fast nichts, ab 3–4 Wochen wird es gut.
  Zwei Pausen pro Jahr sind kaum genauer als eine, kosten aber doppelt. Vier Pausen pro Jahr kippen.
- **Mehr Jahre ersetzen keine Variation.** Mit ±20 % Verschiebungen sinkt der Fehler in vier Jahren nur auf 67 %.
- **Wie schnell?** Nach zwei Jahren mit gleichbleibenden Budgets ist ein Modell mit „Kickstart“-Pausen
  (jeder Kanal einmal 4 Wochen aus, mit Abstand, in den ersten 20 Wochen) nach rund 5 Monaten brauchbar.
- **Was bringt es?** Wer das Budget nach einem Modell mit Pausen umverteilt, holt beim typischen Mix rund +10 %
  ROAS bei gleichem Budget, über 90 % des Möglichen. Ein Modell ohne Pausen verspricht dagegen fast +300 % und
  verliert in bis zu zwei von drei Fällen Geld.
- **Kleine Budgets** (Google und Meta mit je CHF 20 pro Tag, Tagesdaten): Immer an ist nie messbar. Ein
  4-Wochen-Wechselplan (beide an, nur Google, nur Meta, beide aus) zeigt nach 3 Monaten, ob Werbung überhaupt
  wirkt, und nach rund einem Jahr, welcher Kanal besser ist.

## Selber rechnen

```bash
git clone https://github.com/plotti/mmm-wahrheitstest
cd mmm-wahrheitstest
uv run wahrheitstest          # alle Studien (~30 s mit 8 Kernen) und docs/index.html
uv run wahrheitstest --site   # nur die Seite aus results/ neu bauen
uv run pytest
```

Einen eigenen Budgetplan testen:

```python
from wahrheitstest import truth as T, experiments as X

plan = T.Plan("mein_plan", "3 Wochen Pause, 2x pro Jahr", pattern="pulse", block_weeks=3, period_weeks=26)
print(X.quality(X.robustness(plan, seeds=40)))
```

## Aufbau

| Datei | Inhalt |
|---|---|
| `src/wahrheitstest/truth.py` | die erfundene Wahrheit: Kanäle, Formel, Budgetpläne, Tagesdaten für kleine Budgets |
| `src/wahrheitstest/mmm.py` | das Modell: geometrischer Adstock, Log-Sättigung, bayesianische Regression mit Posterior, Response Curves, Budget-Optimierung |
| `src/wahrheitstest/experiments.py` | alle Studien: Pläne, Pausenlänge × Rhythmus, Einführungstempo, ROAS, kleine Budgets |
| `src/wahrheitstest/site.py`, `template.html` | die Seite in `docs/` (d3, eine Datei) |
| `results/*.csv` | die Ergebnisse, aus denen die Seite gebaut wird |

### Die Wahrheit

```
Downloads_t = 650 + 90 · Saison_t + Σ_k β_k · Hill(Adstock_k(Spend_k))_t + Rauschen_t   (σ = 45)
Adstock:  a_t = x_t + (1 − decay) · a_{t−1}
Hill:     a^α / (a^α + K^α)
```

### Das Modell

Bewusst ein einfaches, verbreitetes MMM: pro Kanal `log(1 + s · decay · Adstock(Spend))` mit den
Nachwirkungs-Werten, die eine Analystin ohne Vorwissen ansetzen würde, Saison als Kontrollvariable. Geschätzt wird
bayesianisch (konjugiertes Normalmodell): Jeder Kanal bekommt einen breiten Prior um null, das Modell weiss also
nichts über die Wahrheit, und liefert eine Posterior mit Mittelwert und Unsicherheit. Es kennt die Hill-Form der
Wahrheit nicht. Die Fehler entstehen also so, wie sie auch in
der Praxis entstehen: durch zu wenig Variation in den Daten und eine Modellform, die die Wirklichkeit nur annähert.

## Grenzen

Das ist eine Simulation. Sie zeigt, was ein Modell unter bekannten Bedingungen leisten kann, nicht wie gross
die Effekte in einem bestimmten Unternehmen sind. Wie schnell und wie genau es in der Praxis geht, hängt von der
Grösse der Werbewirkung im Vergleich zum Rauschen ab. Die Forschung, auf die sich das stützt (Google, eBay,
Facebook, QJE, Econometrica), ist auf der Live-Seite verlinkt.

## Lizenz

MIT · Thomas Ebermann, [datapeople.ch](https://www.datapeople.ch)
