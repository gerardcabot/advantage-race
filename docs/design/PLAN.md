*Note: this is the original project plan, written in Catalan on 2026-10-26 and kept as written. The step designs in this folder and `docs/decisions.md` are in English.*

# PySport Analytics Cup 2 — Bàsquet: pla del projecte

Data: 2026-10-26 · Deadline: **2026-12-18** (enviar ≤ 15 des) · Lliurable: repo públic (MIT, funciona sense configuració, sense dades al repo), README ≤1000 paraules + ≤2 figures/taules, **escrit per l'usuari amb les seves paraules**, alineat amb el vídeo, amb instruccions per reproduir en entorn net; vídeo YouTube **≤3 min**, presentat i amb veu de l'usuari: què, per què, com, implicacions i potencial open source (regles actualitzades, verificat al bundle de pysport.org el 2026-11-16).

## Normes
- Cap valor hardcoded: tot paràmetre/llindar s'estima amb dades (validat) o es cita d'una font primària llegida (fitxer a `research/`).
- Cap decisió inventada, assumida o inferida: cada decisió metodològica porta la seva justificació (dada o cita) a `docs/decisions.md` del repo.
- Validació leave-one-game-out (LOGO) a tot model; intervals per bootstrap per partit; resultats negatius es reporten.
- Codi: Python ≥3.12 (a 3.11 arviz 0.x trenca 9 tests; decisió 2026-12-08), type hints, tests (pytest), sense comentaris innecessaris, paquet instal·lable.

## Idea
**"Advantage race": quant dura un avantatge en atac a l'ACB i quant costa dubtar.**
Cada recepció oberta (i, com a extensió, cada desajust per switch) és una cursa entre l'atac (tirar / passar / penetrar) i la defensa (tancar / desfer el switch).

Evidència de les proves (10 partits, 3.387 recepcions): tancament exponencial del defensor, vida mitjana ≈1 s cap a ≈3,5 ft; recepcions obertes perden 6,8 ft; cada segon amb la pilota ≈ −0,05 punts/possessió (robust a efectes fixos jugador-partit). Habilitat de tancament per defensor no identificable amb 10 partits (resultat negatiu a reportar).

Novetat (acotada el 2026-11-19, `docs/research/methods_competing_risks.md` §8 i §9.2): Cervone et al. 2016 (JASA, NBA) ja modelen les decisions del portador (passada, tir, pèrdua) com a riscos competitius amb la distància al defensor més proper, log(1 + d), com a covariable temporal, i la comparen fora de mostra (10% aleatori) amb un model de hazards constants per jugador i tipus (la seva Taula 1). El que és nou aquí: la velocitat de tancament com a covariable de la cursa; "defensa recuperada" com a primer esdeveniment competidor amb les decisions; una comparació leave-one-game-out contra un model que ja coneix tot l'estat a la recepció (distància i velocitat d'aproximació incloses); i dades ACB. Rolland et al. (NBA, descriptiu, condicionat a tir) és el precedent més proper per al temps de tir. Cap repo competidor ho mesura (databallr ho simula amb valors hardcoded).

## Outputs
1. **Mapa de pista:** vida mitjana de l'avantatge per zona i obertura a la recepció (figura 1 del README).
2. **Corba de la cursa:** per dècima després de la recepció, probabilitat de tir / passada / penetració / avantatge perdut i valor esperat de cada opció (figura 2).
3. **Fitxa de jugador:** velocitat de decisió vs cost (shrinkage); resum d'equip descriptiu.
4. **Eina:** paquet Python + visor Streamlit de possessions (avantatge, tancament, decisió frame a frame).

## Pas a pas
| # | Pas | Mètode i justificació | Setmana |
|---|---|---|---|
| 1 | Repo + capa de dades | Descàrrega del tracking des del repo de SkillCorner amb verificació sha256; sync `startFrame == frameIdx`; normalització per (partit, període, equip) a partir de tirs; cistella (±40,75, 0) segons PRIMER | 1 |
| 2 | Suavitzat i error | Butterworth amb tall per anàlisi de residus de Winter sobre les nostres dades (Linke 2020 com a referència de mètode, no de valor); pes per `predError`; frames extrapolats marcats | 1 |
| 3 | Episodis | Recepcions després de passada completa (touches + passes); inici = frame de recepció, fi = acció o pèrdua; refinament del frame de recepció/llançament amb el tracking | 2 |
| 4 | Corba de tancament | Model jeràrquic bayesià exponencial (PyMC) amb error de mesura; vida mitjana per context; comparat amb la corba pooled de les proves | 2–3 |
| 5 | La cursa | Riscos competitius per causa en temps discret, MNLogit sobre files persona-període amb covariables variables en el temps (Putter 2007; Fine-Gray descartat per covariables temporals); motor primari NUTS (protocol D46) i motor MAP penalitzat validat (Laplace + Fellner–Schall) per a simulacions d'error, bootstrap per partit (B = 999) i càlcul secundari del gate. "Avantatge perdut" **sense l'atractor del pas 4** (D51): primer esdeveniment "recuperat" (primer keyframe amb distància ≤ G*) que competeix amb les 5 decisions, i decisions després de la recuperació com a segona transició illness–death (Putter 2007); G* en una graella de definicions publicades (NBA.com 3,5 ft; Daly-Grafstein & Bornn 4 / 6 ft; Rolland 6 ft; cap estimada ni ACB) i un G* estimat amb dades ACB al pas 6 (valor del tir vs distància, LOGO) que es reinjecta al pas 5. Disseny: `docs/design/step5_design.md` v2 | 3–4 |
| 6 | Espai → punts | Valor del triple segons el defensor: contrast de temporada dins de jugador (15.053 tirs, versemblança condicional, folds per jugador: desviació LOGO declarada), quatre resultats pre-declarats i titular només si el gate el confirma; en peus, dos escenaris amb nom (no cota), distància en recollir la pilota principal (330 triples). Tracking, tirs de 2 i G* ACB reportats, sense rerun del pas 5. Penetració per jugador amb shrinkage; passada = valor mitjà de continuar la possessió (decisió de l'usuari 2026-12-04; chance al costat). Horitzó comú de tir, passada i penetració: possessió, amb la continuació del tir proporcional a la probabilitat de fallar. Disseny: `docs/design/step6_design.md` v3.5 | 4 |
| 7 | Cost de dubtar | Efectes fixos jugador-partit + sensibilitat Cinelli & Hazlett 2020; dosi-resposta. IV descartada (exclusió dubtosa) | 5 |
| 8 | Fitxes jugador/equip | Shrinkage bayesià empíric; reliability split-half i entre partits | 5 |
| 9 | Extensió: desajustos | Rols per model de barreja sobre agregats de temporada; mateixa cursa (atac busca vs defensa desfà) | 5–6 |
| 10 | Robustesa | LOGO, bootstrap per partit, sensibilitat de cada paràmetre estimat, efecte de frames extrapolats; **test d'un error de mesura persistent per recepció** al model del pas 4 (D42 suposa errors independents per keyframe, contradit per les dades: Flag a `docs/decisions.md`), amb el seu efecte sobre la corba i el gate del pas 4 | 6 |
| 11 | Lliurament | Visor Streamlit, README (1000 paraules, 2 figures), vídeo ≤3 min, LICENSE MIT, CI | 6–7 |

Gates: després del pas 4 (la corba té senyal amb error de mesura?) i del pas 5 (el model de cursa supera un baseline sense covariables temporals en LOGO?). Si falla, es reporta i es simplifica. El gate 2 té quatre resultats declarats abans, avaluats en aquest ordre (no concloent per convergència / no concloent per regla no calibrada: la simulació nul·la passa en 6 o més de 100 llavors o el motor MAP no valida V4 / passa / falla) i una etiqueta "senyal de cursa" que exigeix passar també amb la definició commit i amb les covariables endarrerides 6 keyframes (`docs/design/step5_design.md` v2.1 §8).

## Riscos
- Efectes moderats; poden encongir amb metodologia correcta.
- Causalitat: només "compatible amb" un cost; sensibilitat explícita.
- 10 partits, 17 equips (14 amb 1 partit, 3 amb 2; corregit 2026-12-08, `plans/verify_step8_design_v1.md`): equip i jugador descriptius.
- Soroll de tracking: ~20% posicions extrapolades; frame de llançament incert.
- Lliçó dels guanyadors 2026: una idea, una figura, eina interactiva; la complexitat no puntua si no es llegeix.

## Context
- Ús d'IA permès (confirmat per l'usuari, 2026-10-26). Participant individual.

## Referències
`research/` (informes complets amb cites literals i marcat llegit/no llegit).
