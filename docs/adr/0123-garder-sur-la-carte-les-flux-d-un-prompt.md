# 0123. Garder sur la carte les flux résiduels d'un prompt

- **Statut** : proposée
- **Date** : 2026-12-28
- **Tickets et PR liés** : #424 ; complète les ADR [0107](0107-prendre-ensemble-les-jetons-d-un-prompt-dans-les-programmes.md) et
  [0109](0109-lire-les-prompts-par-blocs-de-2048-jetons.md)

## Contexte

Un bloc de 2 048 jetons repassait par la mémoire centrale entre deux sous-couches : quinze lignes de 3 072 valeurs par jeton montaient, neuf redescendaient, à chacun des
40 blocs du modèle. Sur les 7,8 s d'un prompt de 2 077 jetons, la carte n'en calculait que 4,7. Répartir le travail de l'hôte sur les cœurs n'en a repris qu'une.

## Décision

- **Les flux résiduels d'un bloc restent dans la mémoire de travail de la carte**, du premier bloc du modèle au dernier. Seuls les scores du routeur, les entrées des experts et les
  lignes des caches d'attention reviennent à l'hôte, qui choisit les experts.
- **Un programme va d'un calcul d'experts au suivant**, par morceaux de 256 jetons : la fin d'un bloc du modèle et le début de l'autre.
- **Ce qui est lu avant les experts et sert après eux a une place pour tout le bloc.** Le reste n'a que celle d'un morceau, que le suivant écrase.
- **La place est prise au chargement** (164 Mio pour Nano, une cinquantaine d'experts), si elle ne dépasse pas un seizième du budget. Sinon, l'ancien chemin sert.
- **La norme lue par l'attention et par les experts garde les bits de l'hôte.** Celui-ci additionne les carrés en double précision. La carte le fait en paires de flottants et arrondit la
  moyenne, la racine et l'inverse en entiers (`rms_norm_exact.comp`). La génération garde sa norme en simple précision, plus rapide.
- L'ancien chemin sert aussi quand on observe les couches ou qu'on impose les choix d'experts.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, horloges laissées au système, une course par ligne, celles d'« Après » sur une machine occupée par ailleurs. « Avant » a déjà le travail de l'hôte réparti sur les cœurs.

| Prompt | Avant (jetons/s) | Après (jetons/s) |
|---|---:|---:|
| Français, 2 077 jetons | 291 | 408 |
| Prose, 2 077 jetons | 290 | 393 |
| Code, 2 077 jetons | 299 | 417 |
| Prose, 11 439 jetons | 280 | 383 |

**Les bits ne changent pas.** Les trois réponses de 256 jetons et celle du long prompt (64 jetons) sont celles d'avant. Comparées une à une sur 2 077 jetons, les étapes des deux
chemins (ce que lisent les sous-couches et ce qu'elles rendent, les flux) sont identiques.

## Alternatives écartées

- **Choisir aussi les experts sur la carte** : elle devrait alors réunir les jetons de chaque expert, et l'hôte doit de toute façon savoir lesquels lire dans l'arène.
- **Prendre la norme en simple précision de la génération** : la lecture n'est pas plus rapide, les réponses changent, et il faudrait des heures de jugement par le processeur pour savoir si
  elles valent les anciennes. Jugées sur trois textes, elles ne départageaient rien.
- **Corriger la racine et l'inverse par leurs restes en flottants** : juste sur lavapipe, faux d'un dernier bit sur 3 lignes de 3 072 valeurs sur 256 avec RADV.
- **Une variante dans `rms_norm.comp`** : le pilote compile alors autrement l'ancienne norme, et la génération change de bits.
- **Un programme par sous-couche et par morceau** : deux fois plus de soumissions pour le même calcul.

## Conséquences

- Sur environ 5 s, les experts en prennent 2,4, dont environ une à lire 22 Go par le lien. C'est la prochaine chose à accélérer.
- HIP, CUDA, Direct3D 12 et Metal n'ont pas la norme exacte (`Device::exactNorms`) : ils gardent l'ancien chemin.
- Une nouvelle sous-couche lue avant les experts et calculée après eux doit recevoir une place de tout le bloc.
