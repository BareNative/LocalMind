# 0174. Copier les experts absents pendant que la carte calcule

- **Statut** : proposée
- **Date** : 2026-12-31
- **Tickets et PR liés** : #493 ; complète l'ADR [0101](0101-calculer-les-experts-absents-sur-la-carte.md), applique l'ADR [0170](0170-choisir-chaque-optimisation-selon-le-materiel.md)

## Contexte

Quand le cache de la carte n'a pas un expert choisi par le routeur, les noyaux le lisent dans la mémoire de l'hôte, à travers le bus. La carte attend alors le bus : avec Mistral 5 Nano sur une Radeon AI PRO R9700, chaque expert absent ajoute environ 0,12 ms, et il en manque en moyenne une vingtaine par passe de 20 ms.

Une partie de la couche ne dépend pas de ces experts : l'expert partagé, et les experts choisis que le cache a déjà.

## Décision

- **Trois fils du processeur, le « coursier », copient les experts absents dans la mémoire de la carte pendant qu'elle calcule le reste de la couche.** Après le routeur, la carte écrit dans une mémoire de l'hôte la liste des experts choisis et des places qui les attendent, puis lève un évènement. Le coursier copie, puis lève un second évènement. La carte n'attend celui-ci qu'au dernier moment qui ne retarde pas la suite.
- **Les fils écrivent eux-mêmes** dans la mémoire de la carte que le bus montre au processeur. Aucune copie n'est soumise à une file.
- **Avant de lever le second évènement, le coursier relit un octet de cette mémoire.** Les écritures peuvent être encore sur le bus quand la carte voit l'évènement ; la lecture ne revient qu'après elles.
- **Le choix se fait au chargement** (`lm.trials`) : les fils et la carte copient tour à tour les mêmes experts, et le coursier sert si ses copies ne prennent pas plus de cinq quarts du temps de la carte. Cette marge vient de ce que la carte calcule pendant ce temps.
- Le coursier n'est pas essayé quand la carte partage la mémoire du processeur, quand elle ne lui montre pas la mémoire où elle garde les experts, ou quand le processeur a moins de huit fils matériels. Il ne sert pas non plus pour un programme de plus de 2 048 demandes, ni quand le cache occupe les 256 blocs permis. La carte lit alors les experts absents elle-même, comme avant.
- `LOCALMIND_COURIER=0` ou `1` impose le choix, pour comparer. La description du moteur le donne (`carriesExperts`).
- Les bits sont les mêmes dans les deux voies. Un scénario compare les deux avec des places qui resservent à chaque passe.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, réponses de 256 jetons, trois tours alternés, moyennes en jetons par seconde :

| Texte | Sans le coursier | Avec | Écart |
|---|---:|---:|---:|
| Prose, prompt court | 88,7 | 91,9 | +3,6 % |
| Code, prompt court | 88,4 | 91,5 | +3,6 % |
| Français, prompt court | 86,9 | 90,4 | +4,0 % |
| Prose, prompt long | 81,2 | 85,0 | +4,7 % |
| Français, prompt long | 95,8 | 99,9 | +4,4 % |
| Code, prompt long | 89,3 | 91,7 | +2,6 % |

Les réponses sont les mêmes. Aucune n'est la première après le chargement, pendant laquelle les caches se remplissent encore ([ADR 0169](0169-remplir-les-caches-pendant-les-premieres-requetes.md)) : celle-là est plus lente, et gagne 0,6 à 2,2 % selon le texte. Dans les passes comparables, le gain est d'environ 0,5 ms quand il manque 10 à 20 experts, et nul quand il n'en manque pas.

Au chargement, quatre experts prennent 0,59 ms aux fils et 0,57 à 0,59 ms à la carte.

## Alternatives écartées

- **Soumettre les copies aux moteurs de copie de la carte.** Ils sont un peu plus rapides (27,6 Go/s contre 22,5) et ne ralentissent presque pas les produits. Mais la carte attendrait une copie soumise après son programme : avec le modèle réel, les deux se sont attendus sans fin et le pilote a dû réinitialiser la file.
- **Faire copier la carte par des noyaux, à côté d'autres étapes.** Aucun gain : ces lectures à travers le bus ralentissent les produits.
- **Partager une couche entre le coursier et la lecture par la carte.** Non essayé : les deux passent par le même sens du bus.

## Conséquences

- Trois fils du processeur sont occupés pendant toute la génération, même quand rien ne manque.
- Si le coursier échoue, il lève tous les évènements pour ne pas bloquer la carte, et la passe se termine par une erreur.
- Seules la Radeon AI PRO R9700 et lavapipe ont été essayées. Ailleurs, la mesure au chargement décide.
- Seul Vulkan est concerné.
