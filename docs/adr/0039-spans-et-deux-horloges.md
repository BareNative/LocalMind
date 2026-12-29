# 0039. Tracer les attentes du moteur, sans mêler l'horloge de la carte à celle de l'hôte

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #195, #194 ; complète l'ADR 0037

## Contexte

`Stats` donne des secondes par partie du modèle, mesurées sur le fil du moteur. Elles ne disent pas si ce temps a été passé
à calculer ou à attendre la carte, le disque ou les experts lancés avant le mélangeur (ADR 0015). Choisir un backend ou un
placement demande cette différence : un travail qui recouvre un autre ne coûte rien, seul le temps exposé à la jointure
allonge la génération. La carte a sa propre horloge (les horodatages Vulkan des programmes), qui n'est pas calée sur celle
de l'hôte.

## Décision

- Le moteur enregistre, à la demande, des **spans** (`lm.timeline`) : segment du modèle, bloc, position, file (fil du moteur,
  fil auxiliaire, fils de calcul, files de la carte, stockage), domaines mémoire et octets d'un transfert, span parent.
- Un span est **exposé** quand il bloque le fil du moteur : une attente ou une copie bloquante. Seuls les spans exposés
  s'additionnent. Le travail des autres fils les recouvre.
- Les durées de l'horloge de la carte sont des spans **sans début**, rangés sous l'attente qui les contient. Elles ne sont
  ni ajoutées ni soustraites à des durées de l'hôte, et les deux horloges ne sont pas calibrées.
- Sans trace demandée, un site de trace coûte le test d'un pointeur. La trace ne change aucun calcul.
- Le nombre de spans est borné ; ceux qui n'entrent pas sont comptés.

## Alternatives écartées

- **Calibrer les horloges** (`VK_EXT_calibrated_timestamps`) : l'extension n'est pas partout, la dérive serait à surveiller,
  et la question posée (combien de temps le moteur attend) se mesure sur l'hôte.
- **Étendre `lm.trace`** pour porter les spans : `lm.trace` importe `lm.engine`, qui les enregistre. Les identifiants sont
  donc dans un module placé sous le moteur, que `lm.trace` résume dans l'historique des requêtes.
- **Un traceur externe** (Tracy, Perfetto) : une dépendance de plus, et rien que le benchmark puisse lire.

## Conséquences

- Les passes de la carte sans horodatage (produits isolés, programmes d'un mélangeur seul) ne donnent que l'attente côté
  hôte : leur temps de calcul sur la carte reste inconnu, et les rapports le disent.
- Sur le chemin sans fil auxiliaire, le moteur attend la répartition des experts entre les fils de calcul. Avec l'arène, les
  lectures ne s'y distinguent pas du calcul : toute la répartition est exposée, sous « worker ». Sans arène, elle compte comme
  du travail du moteur.
- Le temps avec des lectures en vol est un cumul : un span sans début, comme ceux de la carte.
- Un backend natif (ADR 0037) devra donner ses files et ses domaines avec les mêmes noms, ou les ajouter à la liste.
