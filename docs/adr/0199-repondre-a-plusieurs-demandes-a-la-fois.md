# 0199. Répondre à plusieurs demandes à la fois

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #599 ; suite des ADR [0197](0197-tenir-plusieurs-conversations-sans-rien-prendre-a-une-seule.md) et [0198](0198-calculer-plusieurs-conversations-dans-une-passe.md)

## Contexte

L'API faisait attendre chaque demande jusqu'à la fin de la précédente. Le moteur sait maintenant calculer les jetons de plusieurs conversations dans une passe. Il reste à décider qui
entre, quand, et ce que devient une demande seule.

## Décision

**Un seul fil répond à toutes les demandes.** `Engine::serve` les prend une par une à un comptoir (`Desk`) et rend chaque réponse dès qu'elle est finie. Une demande qui arrive pendant
ce temps rejoint les autres, jusqu'à quatre.

**Une demande seule suit le chemin d'avant**, avec ses brouillons et les passages répétés. Dès qu'il y en a deux, chaque passe donne un jeton à chacune, sans brouillon (ADR 0198).

**Un long prompt est lu par morceaux**, de 2 048 jetons pour commencer. Un morceau qui prend plus de 1,25 s divise le suivant par deux, jusqu'à 512 jetons ; un morceau qui prend moins
de 0,5 s le double, jusqu'à 4 096. Une coupe n'est gardée que si elle raccourcit l'attente d'au moins deux tiers de ce que les jetons retirés feraient gagner s'ils comptaient seuls (un tiers de l'attente pour une moitié de morceau) : sinon le morceau reprend sa taille, et une autre coupe n'est essayée
qu'après 32 morceaux trop longs. La durée qu'une réponse peut attendre est ainsi fixée, et la taille suit la machine. Entre deux morceaux, et avant le premier, les réponses en cours
disposent de la moitié du temps que le morceau a pris, et d'au moins quatre passes. `LOCALMIND_PIECE_BESIDE` impose une taille, et la description du moteur donne celle qui sert
(`pieceBeside`).

**Une demande attend son tour** quand :

- elle a une graine et une température non nulle : son tirage ne doit pas dépendre des autres demandes ;
- elle a une image, ou un réglage d'essai des brouillons ;
- les positions de la carte ne suffisent pas à toutes les conversations, avec 1 024 jetons à écrire pour chacune ;
- calculer ensemble s'est montré plus lent que calculer seul. Le moteur compare ce que coûte un jeton dans les deux cas, et réessaie de temps en temps.

**Les autres moteurs** répondent aux demandes l'une après l'autre : c'est ce que fait `serve` par défaut.

**Ce qui veut le moteur pour soi** (charger, décharger, mesurer) attend la fin des réponses en cours et passe avant les demandes qui attendent.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, moteurs de copie actifs, par l'API en flux, température nulle, réponses de 200 jetons.

Une demande seule, avant et après, trois courses de chaque texte, sur trois serveurs neufs :

| Texte | Avant (jetons/s) | Après (jetons/s) |
|---|---:|---:|
| 1 | 74,6 | 75,9 |
| 2 | 114,6 | 113,9 |
| 3 | 112,9 | 111,6 |
| Moyenne | 100,7 | 100,5 |

Plusieurs demandes envoyées au même instant, une course par ligne ; le débit total compte la lecture des prompts :

| Demandes | Jetons/s en tout | Jetons/s de chacune | Plus longue attente entre deux jetons |
|---:|---:|---:|---:|
| 2 | 127 | 72 à 73 | 39 ms |
| 3 | 157 | 59 à 63 | 182 ms |
| 4 | 175 | 50 à 54 | 173 ms |

La taille des morceaux a été choisie ensuite, sur des prompts de 2 086 jetons que le moteur n'avait pas lus, envoyés ensemble (le quatrième n'a que 34 jetons), deux courses par taille :

| Morceau | Deux demandes, jusqu'à la fin | Quatre demandes |
|---|---:|---:|
| 1 024 jetons | 5,8 ; 5,9 s | 9,8 ; 10,6 s |
| 2 048 jetons | 5,3 ; 5,4 s | 8,7 ; 9,0 s |
| 4 096 jetons | 5,4 ; 5,4 s | 8,6 ; 9,0 s |
| Selon le temps mesuré, règle retenue | 5,4 ; 5,5 s | 8,7 ; 9,0 s |

Une première règle visait 0,75 s et réglait la taille en proportion du temps : elle descendait à de petits morceaux et prenait 13,7 à 13,9 s pour quatre demandes. Un petit morceau lit
presque autant d'experts qu'un grand, et dure donc presque autant.

Sans les moteurs de copie, un morceau de 2 048 jetons prend 1,31 s, juste au-dessus de la limite, et sa moitié encore 1,0 s. La règle coupait donc, et ne revenait jamais en arrière.
Mesuré le 2027-01-02 sans ces moteurs, mêmes demandes, second passage de chaque démarrage (six avant, trois après) :

| | Deux demandes | Quatre demandes |
|---|---:|---:|
| Toute coupe gardée | 6,8 à 7,3 s | 12,9 à 13,3 s |
| Une coupe doit raccourcir l'attente | 6,2 à 6,3 s | 10,2 à 10,3 s |

Avec les moteurs de copie, rien ne change : 9,1 à 9,4 s pour quatre demandes.

Avec un long texte de 700 phrases envoyé pendant que deux réponses s'écrivent, celles-ci continuent. Une course de chaque :

| | Morceaux de 1 024 jetons | Selon le temps mesuré |
|---|---:|---:|
| Premier jeton du long texte (7,5 s s'il est seul) | 14,2 s | 11,2 s |
| Plus longue attente entre deux jetons des autres | 0,76 s | 1,12 s |
| Jetons/s de chacune des deux autres | 25 | 24 à 25 |

Chaque réponse courte est celle que la demande reçoit seule.

## Alternatives écartées

- **Un fil par demande, qui se passent le moteur** : chaque jeton demanderait un relais entre fils, et l'ordre des passes dépendrait du système.
- **Attendre la fin d'un groupe pour en former un autre** : une réponse courte attendrait la plus longue.
- **Lire le long prompt d'un trait** : les réponses en cours s'arrêteraient pendant toute sa lecture.

## Conséquences

- Chaque réponse est moins rapide que si elle était seule : c'est le total qui augmente.
- Une demande qui arrive pendant que la première lit son prompt attend la fin de cette lecture.
- Un client qui lit trop lentement retarde les autres, puisqu'un seul fil leur écrit.
- Le bouton d'arrêt de l'interface n'arrête que les demandes de l'interface. S'il n'y en a pas, il arrête celles des clients de l'API.
- L'attente de 1,25 s et la moitié du temps laissée aux autres sont des choix de confort : ils ne dépendent pas de la machine. Seule la Radeon AI PRO R9700 a été mesurée.
