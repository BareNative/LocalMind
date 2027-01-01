# 0189. Arrondir les activations des experts dans le produit qui les calcule

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #403, #505 ; prolonge l'ADR [0128](0128-calculer-les-experts-d-un-prompt-par-les-matrices-cooperatives.md)

## Contexte

Un expert est fait de deux produits. Entre les deux, ses activations sont arrondies en FP8 par blocs de 32. Dans un prompt, c'était une étape à part : elle relisait tout ce que le premier produit venait d'écrire, l'arrondissait et le réécrivait, entre deux barrières. Les horloges de l'ADR [0188](0188-chronometrer-chaque-etape-sur-demande.md) lui donnent 0,25 s des 5,6 s d'un prompt de 11 439 jetons, sans rien d'autre sur la carte.

## Décision

- **Le premier produit par matrices coopératives arrondit ses activations avant de les écrire.** Un groupe de travail en calcule 64 lignes, donc deux blocs entiers : il a déjà tout ce qu'il faut pour trouver l'échelle de chacun.
- **Les bits ne changent pas** : même maximum, même échelle, même arrondi. Le maximum se cherche sur les bits, ce qui est exact parce qu'aucune activation n'est négative.
- **Les autres chemins gardent l'étape à part** : les produits sans matrices coopératives, et les experts d'une réponse, dont un groupe calcule trop peu de lignes pour contenir un bloc.

Rien n'est à mesurer au chargement : la carte fait le même calcul avec une lecture, une écriture et une barrière de moins.

## Mesures

Radeon AI PRO R9700, Ryzen 9 3900X, Mistral 5 Nano, temps avant le premier jeton en secondes, trois courses de chaque version en alternance, mêmes réponses :

| Prompt | Avant | Après | Écart des moyennes |
|---|---:|---:|---:|
| `french-long`, 11 439 jetons | 5,63 ; 5,69 ; 5,69 | 5,47 ; 5,53 ; 5,53 | −2,8 % |
| `prose-long`, 11 439 jetons | 5,71 ; 5,79 ; 5,66 | 5,50 ; 5,51 ; 5,57 | −3,4 % |
| `code-long`, 11 439 jetons | 5,77 ; 5,64 ; 5,67 | 5,45 ; 5,45 ; 5,50 | −4,0 % |
| `prose-short`, 2 077 jetons | 1,16 ; 1,19 ; 1,19 | 1,18 ; 1,17 ; 1,17 | −0,6 % |

Sur le prompt court, l'écart est dans le bruit. Aucune autre carte n'a été essayée.

## Conséquences

- Le shader `grouped_coopmat.comp` porte une deuxième copie de l'arrondi de `fake_quant_fp8.comp` : les deux doivent rester les mêmes. Le test arrondit une seconde fois les activations sur le processeur et vérifie que rien ne bouge.
