# 0200. Proposer les réglages qui changent les réponses, avec leur coût

- **Statut** : proposée
- **Date** : 2027-01-01
- **Tickets et PR liés** : #600, #602 ; complète l'[ADR 0028](0028-reglages-declares-et-choix-automatique.md)

## Contexte

La recherche automatique n'essaie jamais un réglage qui change ce que le modèle calcule (ADR 0028). Qui veut savoir ce que rapporteraient les experts entiers, ou ce que coûte l'arrondi du tronc, doit lancer plusieurs mesures à la main et comparer les chiffres lui-même. Le mode banc d'essai (#600) doit pouvoir montrer ce gain, et dire ce qu'il coûte en fidélité.

## Décision

- **Une recherche mesure ces réglages seulement si on les nomme** (`altering`, ou `--altering <id>`). Chacune de leurs autres valeurs est mesurée seule, à la fin, par-dessus ce que la recherche a retenu.
- **Elle les propose et n'en retient aucun.** Ils sont dans `choice.offers`, jamais dans `choice.values` : un chargement ne les applique que si quelqu'un les a choisis. La règle de l'ADR 0028 ne change pas.
- **Le coût est déclaré avec le réglage**, dans `lm.settings` : la part des positions d'un texte fixé où le jeton que le modèle préfère n'est plus le même, avec l'ADR et la machine d'où vient le chiffre.
- **Une configuration entière se choisit d'un coup** (`setSetting {repository, values}`) : elle remplace tous les choix faits à la main, et elle est refusée si une de ses valeurs ne peut pas agir avec les autres.

| Valeur | Jetons préférés qui changent | Mesure |
|---|---:|---|
| `wholeTrunk` allumé | 4,4 % | ADR 0173, face à BF16 |
| `sixBitTrunk` à `on` | 5,7 % | ADR 0173, face à BF16 |
| `fp8Emulation` éteint | 4,2 % | ADR 0016, face à l'arithmétique de l'entraînement |
| `integerExperts` allumé | 5,3 % | ADR 0016, face à l'arithmétique de l'entraînement |

## Alternatives écartées

- **Mesurer la fidélité sur la machine, à chaque recherche** : `lm.quality` demande une relecture jeton par jeton de la référence, des heures sur le processeur. Il reste l'outil à employer pour un verdict.
- **Parler de « précision perdue »** : un jeton qui change n'est pas une erreur. Avec six bits, 53 questions sur 54 sont justes, comme avec huit (ADR 0173). L'interface parle de jetons qui changent.
- **Retenir un tel réglage quand l'utilisateur a accepté qu'il soit mesuré** : accepter une mesure n'est pas accepter ses effets sur toutes les réponses à venir.

## Conséquences

- Une recherche dure plus longtemps d'une mesure par valeur proposée.
- Les coûts viennent d'un seul modèle et de deux machines. Ils ne s'ajoutent pas : deux réglages ensemble n'ont pas été mesurés.
- Un nouveau réglage de classe `different` doit déclarer un coût : un scénario le vérifie.
