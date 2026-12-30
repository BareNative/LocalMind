# 0170. Choisir chaque optimisation selon le matériel

- **Statut** : proposée
- **Date** : 2026-12-30
- **Tickets et PR liés** : #493 ; complète les ADR [0028](0028-reglages-declares-et-choix-automatique.md) et [0032](0032-choisir-un-reglage-a-la-fois.md)

## Contexte

Les réglages sont déclarés à un seul endroit (ADR 0028) et le banc d'essai choisit parmi eux (ADR 0032). Mais plusieurs optimisations récentes ont été réglées sur une seule carte, une Radeon AI PRO R9700, et s'appliquent partout où le pilote les permet. Une même optimisation peut pourtant ralentir une autre carte : le nombre de jetons à partir duquel une tuile est utile allait de 8 à « jamais » entre deux cartes (ADR 0076). Rien ne disait ce qu'une optimisation doit à ce sujet.

## Décision

Une optimisation dont le gain dépend du matériel suit ces règles :

1. **Elle garde la voie qu'elle remplace**, ou une autre voie sûre, et on peut passer de l'une à l'autre à l'exécution.
2. **Une mesure sur la machine choisit**, partout où elle est abordable. Ce que le pilote déclare dit ce qui peut tourner, jamais ce qui est plus rapide. Le nom d'un fabricant ou d'une carte est un dernier recours, et le code le dit.
3. **Le choix a un niveau** :
   - *au chargement*, pour un noyau qui se chronomètre seul en une fraction de seconde ;
   - *par la recherche automatique* (`--optimise`), pour ce qui ne se voit que sur un prompt ou une réponse entière ;
   - *par le plan*, pour ce qui dépend de la mémoire, des liens et du placement.
4. **Le choix peut être imposé**, et le moteur dit ce qu'il emploie et ce qu'il a mesuré.
5. **Une constante réglée sur une machine a un nom**, un seul endroit, et l'ADR qui la justifie dit sur quelle machine.
6. **Sa classe de résultat est déclarée** (ADR 0028) : seules les voies `identical` et `tolerance` sont choisies automatiquement.

L'inventaire des choix et de leur niveau est tenu dans [`docs/inference/choix.md`](../inference/choix.md). Une optimisation qui dépend du matériel y ajoute sa ligne.

## Alternatives écartées

- **Une table de réglages par carte** : elle serait fausse pour toute carte que personne n'a mesurée, et à refaire à chaque pilote.
- **Tout mesurer au chargement** : ce qui ne se voit que sur un prompt entier demanderait des minutes à chaque démarrage.
- **Exiger la mesure avant toute fusion** : les optimisations qui servent la machine de référence attendraient un banc d'essai que nous n'avons pas encore. Il suffit qu'elles gardent l'autre voie et qu'elles soient dans l'inventaire.

## Conséquences

Plusieurs choix existants ne respectent pas encore la règle ; l'inventaire les montre. Garder deux voies coûte du code et des essais. Nous ne disposons que de quelques machines : on peut vérifier que LocalMind mesure et choisit, pas que son choix est le bon partout.
