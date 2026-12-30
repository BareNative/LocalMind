# 0167. Lancer ensemble les pas des jetons d'un prompt

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403, #493 ; complète l'ADR [0138](0138-une-plage-pour-des-etapes-regulieres.md)

## Contexte

Après l'ADR [0166](0166-calculer-l-attention-eparse-par-quatre-tetes.md), la carte est inoccupée environ 1,04 s sur les 6,32 s que prend la lecture d'un prompt de 11 439 jetons. L'attente se concentre avant les experts de chaque couche. Mesuré côté hôte :

- le choix des experts, leurs listes et leurs tables prennent environ 3 ms par couche, et la carte calcule pendant ce temps ;
- **l'enregistrement du programme suivant prend 8 à 10 ms, et 25 à 35 ms avec une attention** : 1,23 s sur tout le prompt. Un morceau de 4 096 jetons y compte 33 000 à 62 000 pas, car chaque jeton a les siens : lecture et écriture des flux, normes, index, sélection, attention.

Depuis que la carte calcule plus vite, elle finit avant que l'hôte ait enregistré la suite.

## Décision

- **Des pas côte à côte (`Program::abreast`) qui ne diffèrent que par des adresses régulièrement espacées partent en un seul lancement**, un jeton par rang de groupes de travail. Les shaders reçoivent l'écart d'un jeton au suivant.
- Le nombre de valeurs peut aussi croître d'un pas constant : un jeton voit une position de plus que le précédent.
- **Le backend vérifie que ces pas ne partagent rien** : ce qu'un jeton écrit ne touche ni ce qu'un autre lit ou écrit, ni ce qu'il lit lui-même, sauf sur place. S'il ne peut pas le montrer, il enregistre les pas un par un, avec leurs barrières, comme avant.
- Le programme ne change pas : le moteur décrit toujours un pas par jeton, et les autres backends les exécutent ainsi. Le moteur déclare en plus côte à côte la lecture et l'écriture des flux et la somme des experts.

Le regroupement ne dépend pas de la carte, ne change aucun bit et ne retire aucun mode : il n'y a pas de réglage à choisir.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano. L'enregistrement des programmes des couches passe de 1,23 s à 0,24 s sur le prompt long (relevé avant d'y joindre l'attention). Dans le test, 37 jetons passent de 1 001 lancements à 65.

Les deux versions en alternance, 64 jetons générés, mêmes réponses :

| Prompt | Lecture avant (jetons/s) | Lecture après |
|---|---:|---:|
| Prose, 11 439 jetons | 1 789 ; 1 762 | 1 937 ; 1 919 |
| Prose, 2 077 jetons | 1 379 ; 1 312 | 1 378 ; 1 406 |
| Code, 2 077 jetons | 1 318 ; 1 343 | 1 419 ; 1 446 |
| Français, 2 077 jetons | 1 373 ; 1 337 | 1 381 ; 1 488 |

Sur les prompts courts, le gain est du même ordre que l'écart entre deux courses. Aucune autre carte n'a été essayée.

## Alternatives écartées

- **Enregistrer sur plusieurs fils** : le même travail, réparti, avec des tampons de commandes et des barrières à raccorder.
- **Garder les commandes d'un morceau à l'autre**, comme pendant la génération (ADR [0142](0142-garder-les-commandes-d-une-passe-a-l-autre.md)) : les adresses et le nombre de positions changent à chaque morceau.
- **Un pas à plusieurs jetons dans `Program`** : chaque backend devrait l'apprendre, pour un coût qui n'a été mesuré que sur Vulkan.

## Conséquences

- Un shader de ces pas lit le rang de son jeton ; il vaut zéro pour un pas seul.
- Un nouveau pas répété par jeton gagne à être déclaré côte à côte, avec des adresses régulières.
- Un test compare les deux façons bit pour bit, y compris pour des pas qui se recouvrent malgré leur déclaration.
