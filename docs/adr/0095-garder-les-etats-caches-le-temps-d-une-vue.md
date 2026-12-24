# 0095. Garder les états cachés le temps d'une vue, et les lire avec la tête du modèle

- **Statut** : proposée
- **Date** : 2026-12-24
- **Tickets et PR liés** : #349 ; complète les ADR 0008, 0086 et 0094

## Contexte

#349 demande deux vues de l'espace latent : la place des tokens les uns par rapport aux autres, et ce que le modèle répondrait s'il s'arrêtait à chaque couche (la « lecture par la
tête », *logit lens*). Les deux ont besoin des états cachés. La sonde de l'ADR 0086 ne les garde pas, parce qu'ils permettent de retrouver le texte ; le panneau de l'ADR 0094 ne
montre aucun texte pour la même raison.

## Décision

- **L'état gardé est ce que la tête lirait** après chaque couche : les flux du résiduel mélangés et normés comme pour la réponse. Il pèse un tiers des trois flux, et les deux vues
  parlent du même objet. Après la dernière couche, sa lecture est la réponse du moteur : un scénario le vérifie sur le processeur et sur chaque carte.
- **Les états ne sont gardés que si une vue les demande**, avec le texte de leur token, pour les derniers tokens qui tiennent dans 128 Mio : 273 avec Mistral 5 Nano. Dix secondes sans
  demande, et ils sont oubliés. Ils restent en mémoire : rien ne les écrit.
- **Un second interrupteur, éteint au départ**, les demande dans le panneau « Modèle ». Il dit qu'il montre le texte. Sans lui, le panneau reste ce que décrit l'ADR 0094.
- **La lecture se fait pour un token choisi, pas pour tous.** Elle passe entre deux tokens d'une réponse en cours, sans en changer le texte, ou tout de suite si le moteur est libre.
  Quand la vue suit le dernier token, elle attend que celui-ci ne change plus.
- **Le nuage est la projection des états sur leurs deux premières composantes principales**, à une couche choisie. La vue dit quelle part de la variance ce plan montre.

Avec Nano, sur une machine occupée par ailleurs (Radeon AI PRO R9700, 24 Gio pour le modèle, 130 tokens lus deux fois dans chaque mode) : garder les états ralentit la génération de 3,5 %
(intervalle à 95 % : 0,1 à 7,1 %), en plus de la sonde. La lecture d'un token après ses 40 couches prend 0,18 s sur la carte et 0,33 s sur le processeur, le nuage de 273 tokens
0,02 s. Pour une réponse de 273 tokens, ce plan montre 14 à 17 % de la variance selon la couche : la vue le dit, et n'est qu'un aperçu. À chacune des 40 couches, la projection a été
comparée à celle de numpy sur les mêmes états.

## Alternatives écartées

- **Garder les flux séparément** : trois fois la mémoire, et la tête ne lit que leur mélange.
- **Lire chaque token de la réponse** : 0,18 s par token, contre 0,03 s pour le calculer.
- **Chercher une composante après l'autre** par produits répétés : quand deux composantes pèsent presque autant (9,8 et 9,6 % à la couche 12), la recherche n'aboutit pas. Huit directions
  sont suivies ensemble.
- **UMAP ou t-SNE** : ils séparent mieux les groupes, mais leurs distances ne se lisent pas, et le dessin change d'un calcul à l'autre.
- **Calculer la projection dans la page** : il faudrait lui envoyer les états, 3 Mio par couche avec Nano.
- **Une lecture corrigée par couche (*tuned lens*)** : elle demande d'entraîner une matrice par couche. Les premières couches restent donc peu lisibles.
- **Dessiner nativement** : quelques centaines de points tiennent dans un SVG.

## Conséquences

- Le panneau montre du texte de la conversation quand l'utilisateur le demande. Aucun texte n'entre dans le journal ni dans l'historique par ce chemin (ADR 0008).
- Un token lu avant l'ouverture de la vue n'a pas d'état : la vue le dit.
- Le moteur dense n'a ni sonde ni lecture.
