# 0148. Juger une proposition à partir d'une chance sur deux

- **Statut** : proposée
- **Date** : 2026-12-29
- **Tickets et PR liés** : #408, #493 ; remplace le seuil de 60 % de l'[ADR 0111](0111-ne-proposer-que-ce-qui-sera-sans-doute-accepte.md)

## Contexte

Le seuil de 60 % datait d'un moteur où une proposition refusée coûtait 15 ms et une acceptée en économisait 17. Depuis, un deuxième ou un troisième jeton dans une passe coûte environ 4 ms, et une passe d'un seul jeton environ 14.

## Décision

- **Une proposition est jugée si elle a 50 % de chances d'être acceptée** avec celles qui la précèdent.
- **La suivante n'est toujours calculée qu'au-dessus de 90 %** : son calcul par le drafter, lui, n'est pas devenu moins cher.

## Mesures

Mistral 5 Nano sur Radeon AI PRO R9700, 700 jetons à température 0, seuils essayés tour à tour, en jetons/s ; les réponses sont les mêmes. Une valeur par série.

| Texte | 0,6 | 0,5 |
|---|---:|---:|
| Prose, tronc entier | 82,4 ; 81,6 ; 81,3 | 84,9 ; 84,2 ; 84,3 |
| Français, tronc entier | 92,8 ; 94,8 ; 91,2 | 96,1 ; 95,8 ; 92,5 |
| Code, tronc entier | 83,7 ; 84,0 ; 82,9 | 84,2 ; 83,6 ; 85,0 |
| Réécriture, tronc entier | 148,7 | 149,2 |
| Prose, par défaut | 58,7 | 59,2 |
| Français, par défaut | 67,5 ; 66,7 | 67,0 ; 66,9 |
| Code, par défaut | 69,7 | 71,0 |

Autres essais, tronc entier, une course chacun :

| Seuils (juger, continuer) | Prose | Français | Code |
|---|---:|---:|---:|
| 0,4 et 0,9 | 82,8 | 94,5 | 84,7 |
| 0,3 et 0,9 | 83,0 | 96,9 | 84,5 |
| 0,6 et 0,8 | 82,2 | 95,2 | 83,9 |
| 0,5 et 0,75 | 83,5 | 96,3 | 82,9 |

## Alternatives écartées

- **Un seuil calculé à partir des durées mesurées sur la machine** : entre 0,3 et 0,5, les écarts sont dans le bruit, et un tirage à graine fixée ne serait plus reproductible. À reprendre si une autre carte montre un optimum éloigné.

## Conséquences

- Le seuil reste réglé sur une seule carte et un seul modèle.
