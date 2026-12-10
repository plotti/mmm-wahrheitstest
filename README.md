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
uv run --extra pymc wahrheitstest --models  # msmp gegen pymc-marketing (Kernpläne, 20 Seeds, ~30 min)
uv run wahrheitstest --models msmp            # nur msmp neu, pymc-Läufe bleiben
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
| `src/wahrheitstest/msmp_core.py` | Kern von msmp, unserem Kundenmodell: `adstockv3`, Log-Sättigung, `my_bayes` (1:1 aus dem R-Original portiert) |
| `src/wahrheitstest/mmm.py` | msmp auf die Testdaten angewandt: Fit, Response Curves, Budget-Optimierung |
| `src/wahrheitstest/pymc_mmm.py` | der Herausforderer: pymc-marketing MMM mit geschätzter Nachwirkung und Sättigung, NUTS-Sampling |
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

Getestet wird **msmp**, das MMM, das wir bei Kunden einsetzen (ursprünglich R, nach Python portiert und Zahl für Zahl
gegen das Original geprüft). Pro Kanal `log(1 + Scale · adstockv3f(Spend, decay))` mit den Nachwirkungs-Werten, die
eine Analystin ohne Vorwissen ansetzen würde, Saison als Kontrollvariable, geschätzt mit `my_bayes`: einer
bayesianischen Regression mit Normal-Priors in geschlossener Form. Wie in unseren Kundenmodellen sind alle Priors
`mean 0, sd 1e12`. Die Posterior-Mittelwerte sind damit identisch mit einer gewöhnlichen Regression (OLS); das
Bayes-Gerüst liefert die Unsicherheit dazu. Nachwirkung und Sättigung schätzt msmp nicht. Es kennt die Hill-Form der
Wahrheit nicht. Die Fehler entstehen also so, wie sie auch in der Praxis entstehen: durch zu wenig Variation in den
Daten und eine Modellform, die die Wirklichkeit nur annähert.

**Ein Fehler, den der Test gefunden hat.** Das ursprüngliche `adstockv3` skaliert jeden Impuls so, dass seine Wirkung
über die *restliche* Datenreihe dem Impuls entspricht. Am Ende der Daten wird die Nachwirkung dadurch aufgebläht
(konstanter Spend 100, decay 0.3: die letzte Woche steht bei 204). Mit dem Pausen-Plan stimmte das Vorzeichen deshalb
nur in 76 % statt 99 % der Fälle. `adstockv3f` normiert jeden Impuls über sein ganzes Profil und ist seit Dezember 2026
in msmp. Alle Ergebnisse sind damit gerechnet; die alte Fassung lässt sich mit
`wahrheitstest --models msmp_v3` zum Vergleich rechnen.

### Reicht eine einfache Regression? msmp gegen volles Bayes (pymc-marketing)

`pymc_mmm.py` rechnet dieselben Daten mit dem MMM von [pymc-marketing](https://www.pymc-marketing.io) (geometrischer
Adstock bis 8 Wochen, logistische Sättigung, Saison als Kontrolle), so wie man es out of the box bekommt: mit den
Default-Priors, Nachwirkung und Sättigung pro Kanal mitgeschätzt, Posterior per NUTS (4 Ketten à 500 Draws).
Gleiche Simulationen (gleiche Seeds) wie für msmp, die fünf Kernpläne mit je 20 Durchläufen.

| Budgetplan (20 Durchläufe) | Reihenfolge richtig | Bester Kanal erkannt | Fehler Always-on | Fehler TV, OOH |
|---|---|---|---|---|
| | Regression / Bayes | Regression / Bayes | Regression / Bayes | Regression / Bayes |
| gleichbleibend | 47 % / 33 % | 35 % / 10 % | 539 % / 478 % | 31 % / 15 % |
| ±20 % zufällig | 52 % / 53 % | 40 % / 60 % | 118 % / 323 % | 31 % / 14 % |
| ±50 % zufällig | 67 % / 62 % | 55 % / 65 % | 69 % / 53 % | 33 % / 14 % |
| ±20 % gegenläufig | 73 % / 32 % | 35 % / 5 % | 118 % / 388 % | 31 % / 15 % |
| **4 Wochen Pause pro Kanal und Jahr** | **90 % / 80 %** | **95 % / 100 %** | **48 % / 29 %** | **33 % / 12 %** |

Reihenfolge: Anteil der Paare von Always-on-Kanälen, die nach geschätzter Rendite richtig geordnet sind.

Budget nach dem Modell umverteilt (Pausen-Plan, 20 Durchläufe, gemessen an der Wahrheit): beim typischen Mix
**+9.5 %** ROAS mit der Regression, **+8.6 %** mit vollem Bayes (möglich: +10.3 %), beim deutlich schiefen Mix
+16.4 % / +16.1 % (möglich: +17.7 %), in keinem Durchlauf ein Verlust. Versprochen hatte die Regression vorab
+28 %, das Bayes-Modell +9 %: Wohin das Geld soll, wissen beide, wie viel es bringt, schätzt Bayes realistischer.

**Fazit:** Mit Pausen trifft die Regression dieselben Entscheidungen wie das volle Bayes-Modell (welcher Kanal
besser ist, wohin das Budget soll) und rechnet dabei rund 1 ms statt 23 s pro Modell. Für die rund 2'800
Wochenmodelle dieser Studie sind das wenige Sekunden statt rund 18 Stunden auf einem Kern. Volles Bayes ist bei der
genauen Höhe präziser, vor allem bei TV und OOH, weil es die Sättigungskurve schätzt statt sie anzunehmen; das zählt,
wenn man weit über bekannte Budgets hinaus plant. Ohne Variation hilft keines der beiden; das Bayes-Modell
überschätzt dann sogar systematisch, weil die Default-Priors grosse, positive Effekte zulassen.

### Warum kommt eine gewöhnliche Regression so weit?

Der Plan macht den grossen Unterschied, das Modell den kleinen: Pausen senken den Fehler der Regression um den
Faktor 11 (539 % → 48 %), das volle Bayes-Modell danach noch um den Faktor 1.7 (48 % → 29 %).

1. **Die Grundform stimmt.** Die Wahrheit ist additiv (Grundniveau + Saison + Kanäle + unabhängiger Zufall). Nach der
   Transformation pro Kanal ist das eine lineare Regression; bei exakter Form wäre OLS die genaueste unverzerrte
   Schätzung (Gauss-Markov). Ein Bayes-Modell mit flachen Priors landet beim selben Ergebnis.
2. **Die Nachwirkung muss nicht genau stimmen.** Die Rendite ist eine Summe über zwei Jahre; ob die Wirkung in der
   Werbewoche oder drei Wochen später kommt, ändert die Summe kaum.
3. **Der Logarithmus reicht im genutzten Bereich.** Zwischen null und dem heutigen Budget krümmen sich Log und
   S-Kurve ähnlich. Erst bei nie gefahrenen Budgets (3×) überschätzt msmp die Always-on-Kanäle etwa um das Doppelte.
4. **Entscheidend ist die Schwankung im Signal.** Bei gleichbleibenden Budgets schwankt der Modell-Input eines
   Always-on-Kanals im Fenster um rund 2 %, mit Pausen um rund 17 %. Eine Konstante ist vom Grundniveau nicht zu
   unterscheiden, mit keiner Methode. Ein besseres Modell kann fehlende Schwankung nur mit Annahmen auffüllen.

## Grenzen

Das ist eine Simulation. Sie zeigt, was ein Modell unter bekannten Bedingungen leisten kann, nicht wie gross
die Effekte in einem bestimmten Unternehmen sind. Wie schnell und wie genau es in der Praxis geht, hängt von der
Grösse der Werbewirkung im Vergleich zum Rauschen ab. Die Forschung, auf die sich das stützt (Google, eBay,
Facebook, QJE, Econometrica), ist auf der Live-Seite verlinkt.

## Lizenz

MIT · Thomas Ebermann, [datapeople.ch](https://www.datapeople.ch)
