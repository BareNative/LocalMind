# 0203. Ouvrir LocalMind sur un mode banc d'essai

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #600, #605, #606 ; s'appuie sur les ADR [0200](0200-proposer-les-reglages-qui-changent-les-reponses.md), [0201](0201-noter-une-machine-par-un-echange-type.md) et [0202](0202-proposer-des-modeles-verifies.md)

## Contexte

LocalMind s'ouvrait sur une page qui montre tout : machine, modèles, réglages, mesures, conversation. La recherche des meilleurs réglages, qui fait la différence de vitesse, y était un panneau parmi d'autres, et beaucoup de gens ne la lançaient pas.

## Décision

- **Sans option de ligne de commande, l'application s'ouvre sur le banc d'essai** : les derniers résultats s'il y en a, sinon l'écran qui lance la mesure. Avec une option, quelle qu'elle soit, elle s'ouvre sur la page complète : qui demande quelque chose l'obtient. Un clic passe de l'un à l'autre.
- **Trois écrans** : avant (modèle, durée, optimisations qui changent les réponses à essayer), pendant (l'essai en cours contre la valeur en place, les vitesses, la file des médailles, le classement), après (score, podium, options moins fidèles avec leur coût, modèles conseillés).
- **Le choix reste à l'utilisateur** : la configuration retenue s'applique seule, une autre place du podium s'adopte d'un clic, et une option qui change les réponses dit combien de tokens changent, et d'où vient ce chiffre. La vitesse annoncée pour une place combinée à des options est signalée comme une estimation.
- **Les dessins sont les nôtres.** Composants et boîtiers sont des formes génériques en projection isométrique ; technologies et réglages ont une médaille gravée, dont la matière dit la famille. Les logos des constructeurs sont des marques, et le dépôt est redistribué. Le nom est toujours écrit à côté.
- **Le boîtier est supposé** d'après le processeur, les cartes et le nom de la machine. Rien ne le dit de façon sûre : un clic en prend un autre, et le choix est retenu.
- **L'affichage ne prend pas à la mesure** : pendant la course, rien ne bouge en continu, et la page suit la télémétrie, deux fois par seconde. Les ventilateurs, qui tournent par pas le reste du temps, s'arrêtent : sur un Mac M2, la page prenait 3 à 5 points de GPU avec eux, autant que certains gains mesurés, et 0 à 1 point sans eux, dans le bruit du relevé (moyennes sur 10 s). Elle occupe alors un à deux dixièmes d'un cœur, captures de l'outil de mesure comprises.

## Alternatives écartées

- **Une application à part** : deux interfaces à tenir, et le résultat ne servirait pas à la conversation.
- **Des rendus 3D (WebGL)** : ils occuperaient la carte que l'on mesure, et manquent à certaines vues web.
- **Lancer la mesure dès l'ouverture** : elle dure plusieurs minutes et occupe toute la machine.

## Conséquences

- Un nouveau réglage doit avoir sa médaille : la vérification de la fenêtre échoue sinon.
- La liste des modèles du hub n'est plus demandée au démarrage, mais à l'ouverture de la page complète.
