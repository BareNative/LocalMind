# 0028. Déclarer les réglages à un seul endroit et borner ce que le choix automatique peut changer

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #87, #88

## Contexte

Les réglages de vitesse et de mémoire étaient dispersés : `LoadOptions`, `SamplingOptions`, drapeaux de la ligne de commande,
constantes du moteur et décisions du planificateur. Le mode benchmark (#87) doit les mesurer, en choisir certains tout seul et
les laisser tous régler à la main.

Ils ne sont pas équivalents. Certains ne changent rien au résultat (nombre de fils, taille des lots du prompt). D'autres font la
même arithmétique du modèle ailleurs ou dans un autre ordre : les experts calculés sur le GPU et sur le CPU diffèrent dans les
derniers bits, comme les produits des modèles denses. D'autres enfin changent ce que le modèle calcule : sans l'émulation FP8 de
l'entraînement, ou avec les experts entiers W4A8 (ADR 0016), les sorties divergent.

## Décision

Chaque réglage est déclaré une fois, dans `lm.settings` : identifiant, valeurs, valeur par défaut, composant sur lequel il agit,
ce qu'il demande (GPU, mélange d'experts, drafter), ce dont il dépend, s'il faut recharger le modèle, son drapeau et sa classe de
résultat :

- `identical` : mêmes résultats au bit près ;
- `tolerance` : même arithmétique du modèle (mêmes poids, mêmes arrondis), sur un autre périphérique ou dans un autre ordre :
  seuls les derniers bits des sommes flottantes changent ;
- `different` : le modèle calcule autre chose.

Un choix automatique n'est fait que parmi les réglages `identical` et `tolerance`. Un réglage `different` peut être mesuré et
choisi à la main, jamais retenu tout seul, même s'il est plus rapide. Un choix à la main l'emporte toujours sur un choix
automatique, et un réglage que personne n'a choisi reste ce que LocalMind ferait sans la liste : sa valeur par défaut, ou le
plan du planificateur.

Les identifiants sont des noms stables : ils figurent dans la ligne de commande, l'interface et les fichiers de résultats.

## Alternatives écartées

- **Exiger l'identité au bit près pour le choix automatique** : elle interdirait de choisir entre CPU et GPU, le choix qui
  compte le plus, pour une différence que l'utilisateur ne peut pas distinguer du hasard d'un tirage à température non nulle.
- **Une tolérance chiffrée sur les logits** : elle dépend du modèle, du prompt et de la longueur ; en génération gloutonne, un
  seul token départagé autrement change toute la suite. La classe est donc déclarée par la nature de la différence, et le
  benchmark signale toute divergence du texte avec la référence.
- **Des réglages déduits des structures d'options** : C++ ne permet pas encore d'en tirer les libellés, les bornes et la classe.

## Conséquences

Ajouter une optimisation demande une déclaration et la ligne d'`apply()` qui la lit ; la ligne de commande, le benchmark et
l'interface la montrent alors. Les scénarios vérifient que chaque réglage est lu et que ceux déclarés `identical` gardent les
identifiants des tokens. La classe d'un réglage est une affirmation de son auteur : la revue doit la contrôler.
