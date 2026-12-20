# 0034. Comparer les mesures dans l'interface : graphiques en HTML, chacun avec son tableau

- **Statut** : proposée
- **Date** : 2026-12-20
- **Tickets et PR liés** : #87, #93

## Contexte

Un benchmark ne sert que si l'utilisateur voit quelle configuration est la plus rapide, de combien, et à quel coût en mémoire,
sans croire une valeur qu'il ne peut pas vérifier. L'interface n'a aucune dépendance (AGENTS.md) : pas de bibliothèque de graphes.

## Décision

- Le benchmark se lance depuis l'interface : modèle, niveau, recherche ou mesure des réglages actuels, référence ou non. La durée
  attendue est annoncée avant, d'après le plan de placement (`benchmarkEstimate`), et dite **estimation**. Pendant la mesure :
  avancement, temps écoulé et restant, annulation. Ce qui était mesuré à l'annulation est gardé.
- Les graphiques sont des barres en HTML et CSS, sans dépendance. **Chacun est accompagné du tableau des mêmes valeurs**, qui en
  est aussi l'alternative textuelle ; le graphique dit en une phrase ce qu'il montre (`role="img"`).
- La référence est **hachurée** et porte une pastille, la configuration choisie porte une pastille : la couleur ne porte jamais
  seule une information. Un essai abandonné, en échec ou instable le dit.
- Quatre graphiques : vitesse de génération et de lecture du prompt (médiane et étendue des courses), RAM au pic et VRAM. Un
  cinquième montre **l'effet de chaque valeur essayée seule** par rapport à ce qui était gardé, pertes comprises, avec la
  différence de mémoire et le fait que la réponse change ou non.
- Deux mesures se comparent côte à côte, configuration par configuration (les réglages en sont la clef).
- Ce qui est estimé est séparé de ce qui est mesuré : l'estimation du plan est écrite à part et dite telle ; une mesure périmée
  (machine, pilote, modèle, version ou prompts changés) est signalée avec la raison et n'est plus utilisée pour choisir.
- Les mesures s'exportent en JSON, tel qu'elles sont gardées.

## Alternatives écartées

- **Une bibliothèque de graphes** : une dépendance pour cinq graphiques de barres.
- **Du SVG pour les barres** : le texte, le retour à la ligne et la lecture d'écran y sont plus pénibles qu'en HTML.
- **Montrer seulement la meilleure configuration** : l'utilisateur ne verrait pas ce que chaque réglage coûte.

## Conséquences

La page de benchmark est un module de plus à tenir à jour avec le format des résultats (ADR 0029, 0032) ; la vérification de
fenêtre dessine des résultats fabriqués pour s'assurer que chaque graphique a son tableau.
