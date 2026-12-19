# 0010. Charger le drafter seulement là où la mesure montre un gain

- **Statut** : acceptée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #2, #49

## Contexte

La prédiction multi-tokens fait proposer jusqu'à trois tokens par le drafter, que le tronc juge en une passe (ADR 0009 pour
le retour en arrière). Elle accélère la génération seulement si cette passe et le brouillon coûtent moins que les tokens
acceptés lus un à un. Le drafter pèse 1,7 Gio de plus.

Mesuré avec `localmind --run`, génération gloutonne de 120 tokens, trois prompts (anglais, code, récit), Ryzen 9 3900X,
96 Gio de DDR4, Radeon AI PRO R9700 32 Go, Linux, RADV. De 55 à 69 % des propositions sont acceptées.

| Calcul | sans MTP (tokens/s) | avec MTP (tokens/s) | écart |
| --- | --- | --- | --- |
| CPU seul | 3,06 / 3,03 / 3,15 | 3,33 / 3,82 / 3,32 | +5 à +26 % |
| GPU | 9,09 / 9,78 / 9,50 | 5,15 / 6,39 / 5,58 | −35 à −43 % |

Sur le GPU, chaque couche d'une passe reste calculée token par token : une passe de quatre tokens coûte de trois à quatre
fois un token seul (255 à 333 ms contre 75 ms), alors qu'environ 1,5 proposition sur trois est acceptée.

## Décision

Le planificateur ne charge le drafter que sur une machine qui calcule sur son CPU et dont la RAM contient tous les experts
routés avec lui : c'est le seul cas où un gain a été mesuré. Partout ailleurs il ne le charge pas, par prudence et non parce
qu'une perte y a été mesurée, le GPU ci-dessus excepté. La façade applique le plan au chargement ; `--mtp on|off` (et l'argument `drafter` de `load`) permet de
forcer.

## Alternatives écartées

- **Toujours charger le drafter** : sur GPU, la génération ralentit d'un tiers ou plus.
- **Lire les poids une seule fois par passe sur le GPU**, avec un shader à quatre vecteurs : essayé, les résultats sont
  identiques au bit près, mais la passe de quatre tokens a duré 329 ms contre 288 ms avec le shader à un vecteur. Le
  temps n'est pas dans la relecture des poids du tronc.
- **Mesurer le gain à chaque chargement** : il dépend du texte autant que de la machine (+5 à +26 % ci-dessus).

## Conséquences

- Sur CPU seul, les sorties gloutonnes sont identiques avec et sans MTP.
- Sur GPU avec MTP forcé, elles peuvent différer quand le cache ne contient pas tous les experts : un expert calculé par
  le GPU et le même calculé par le CPU diffèrent aux derniers bits, et la spéculation change ce que le cache contient. Sans
  cache d'experts, les sorties redeviennent identiques.
- Le gain sur GPU demande une passe qui groupe vraiment le travail de ses tokens (experts, mémoires récurrentes, attention).
  Quand elle existera, cette décision sera à remesurer.
- Restent supposés, faute de mesure : la perte quand des experts sont lus sur le SSD ; la perte sur les autres GPU que la
  R9700, petits GPU et mémoire unifiée compris ; la vitesse en génération échantillonnée et en long contexte. Une mesure
  qui contredit l'une de ces suppositions appelle une ADR qui remplace celle-ci.
