# 0157. Garder dans l'arène les doubles des experts de passage

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #403 ; complète les ADR [0113](0113-garder-sur-la-carte-les-experts-qu-elle-vient-de-lire.md), [0153](0153-laisser-l-arene-manquer-plus-d-experts.md) et [0154](0154-ne-pas-attendre-les-experts-recrits.md)

## Contexte

L'arène et le cache de la carte tiennent ensemble tous les experts, et beaucoup sont dans les deux. Quand un expert quitte la carte sans avoir de double dans l'arène, la carte l'y recopie. Il prenait la place de celui qui le remplace, puisque la carte vient de le recevoir. Mais un nouvel arrivant est souvent le prochain à partir : sans double, il faut le recopier à son tour. Ces copies passent dans la file avant le programme du drafter, qui les attend.

## Décision

- **L'expert recopié prend dans l'arène la place d'un expert que la carte gardera longtemps** : le plus demandé de 64 tirés au sort parmi ceux qu'elle tient et qui ont un double. Les nouveaux arrivants gardent le leur.
- **Un expert logé dans une place prêtée par la lecture des prompts (ADR 0135) n'est pas choisi** : cette place est reprise au prompt suivant.
- **Le tirage a son propre générateur** : les admissions, que les traces rejouent, ne changent pas. La trace dit déjà quel expert cède sa place.
- Les statistiques comptent ces copies (`expertWriteBacks`).

## Mesures

Radeon AI PRO R9700, Mistral 5 Nano, `--run`, 700 jetons, prompts de 2 077 jetons ; les textes sont les mêmes :

| Prompt | Avant (jetons/s) | Après | Copies, avant | Après |
|---|---:|---:|---:|---:|
| Prose | 82,7 ; 82,3 | 83,6 ; 84,0 | 1 306 ; 1 298 | 575 ; 635 |
| Code | 82,7 ; 82,2 | 83,5 ; 83,2 | 1 438 | 696 ; 663 |
| Français | 90,9 | 91,8 | non compté | 704 |

Les copies d'avant viennent de courses d'un prototype, pas de celles de la même ligne.

## Alternatives écartées

- **Faire céder aussi, quand l'arène lit un expert sur le disque, la place du double le plus demandé** : encore moins de copies (317 et 555 sur la prose, 490 sur le code), mais pas de gain de vitesse visible, et les traces enregistrées avant ne se rejoueraient plus.

## Conséquences

- Mesuré sur une seule carte. Le gain dépend de ce qui manque à l'arène : il est nul quand elle tient tous les experts.
