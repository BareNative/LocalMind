# 0078. Rejouer les lancements CUDA par graphes, reconnus à leur forme

- **Statut** : proposée
- **Date** : 2026-12-23
- **Tickets et PR liés** : #201, #194

## Contexte

Un programme du moteur est une suite de lancements, donnés un par un au pilote. Sur une RTX 4060 Ti, chacun coûte à l'hôte
environ 6,5 µs sous Windows et 5 µs sous Linux dans WSL. Un graphe CUDA rejoue une suite entière en un appel : 1000 petits noyaux passent
de 6,4 ms à moins de 0,1 ms de temps hôte, et de 6,4 à 0,8 ms en tout, un dixième des nœuds ayant changé d'arguments.

Une réponse de 40 jetons de Mistral 5 Nano demande près d'un million de lancements, en suites de 316 au plus. L'hôte y passait 9,7 s ; avec
des graphes, 1,9 s.

Quatre paires de courses alternées, 64 jetons, Windows, écart médian entre jetons :

| Paire | Lancements | Graphes | Rapport |
|---|---:|---:|---:|
| 1 | 768 ms | 400 ms | 0,52 |
| 2 | 679 ms | 540 ms | 0,79 |
| 3 | 592 ms | 341 ms | 0,58 |
| 4 | 628 ms | 782 ms | 1,25 |

Un autre programme se servait de la carte pendant ces courses, et la quatrième paire va dans l'autre sens. Ce n'est pas une mesure au
sens du protocole : ce qui porte la décision est le temps hôte des lancements, divisé par cinq, dont le compte ne dépend pas de ce
voisin.

## Décision

`CudaContext` retient les lancements qui se suivent sur un flux, et rejoue par un graphe une suite déjà vue. Le périphérique à flux et le
moteur n'en savent rien.

- La clé est la forme : le flux, les noyaux, leurs nombres de groupes. 64 graphes au plus ; une suite de moins de 8 lancements est
  donnée un par un.
- Les arguments de chaque nœud sont comparés à ceux demandés avant chaque rejeu, et mis à jour s'ils diffèrent.
- Rendre une allocation ou un flux oublie tous les graphes.

Aucun réglage ne l'expose : le résultat est le même bit pour bit, et le choix ne dépend pas du modèle.

## Alternatives écartées

- **Des lancements ordinaires** : plus simples, mais ils coûtent à chaque jeton un temps que la carte passe à attendre.
- **Un graphe par programme, construit par le moteur** : il faudrait que `lm.compute` connaisse CUDA, et prévoir chaque forme.
- **Mettre aussi les copies et les événements dans le graphe** : leurs adresses hôte changent à chaque soumission, et les mesures de durée
  par partie disparaîtraient.
- **Des arguments indirects, lus par les noyaux dans une table** : il n'y aurait plus rien à mettre à jour, mais les noyaux
  différeraient de ceux de HIP.

## Conséquences

Une erreur de lancement est connue plus tard : à la fin de la suite, au lieu de l'appel lui-même. Un programme commence sur la carte quand sa
première suite est complète. Chaque lancement copie ses arguments, 192 octets au plus.

À revoir si les suites deviennent courtes, ou si un pilote rend les lancements beaucoup moins chers.
