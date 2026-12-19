# 0021. UTF-8 sous Windows par le manifeste de l'application

- **Statut** : proposée
- **Date** : 2026-12-19
- **Tickets et PR liés** : #15

## Contexte

Le cœur traite les `char` comme de l'UTF-8 : prompts, JSON, noms de dépôts, chemins. Sous Windows, les arguments de `main`,
les variables d'environnement et les fonctions système en `A` suivent la page de codes du processus, par défaut celle de la
machine (1252 sur la RTX 4060 Ti d'essai). Un prompt accentué donné à `--run` y arrivait en CP1252 : le modèle lisait un texte
corrompu et la sortie JSON n'était pas de l'UTF-8 valide. Un chemin accentué reçu en UTF-8 ne s'ouvrait pas.

## Décision

Les exécutables déclarent `activeCodePage` UTF-8 dans leur manifeste (`src/app/utf8.manifest`), et `localmind` passe la console
en UTF-8 le temps de son exécution.

## Alternatives écartées

- **Les API larges (`wmain`, `CreateFileW`, `_wgetenv`) avec conversion à chaque frontière** : beaucoup de code propre à
  Windows, et chaque nouvel appel est une occasion d'oubli.
- **`setlocale(LC_ALL, ".UTF-8")`** : ne change ni les arguments de `main` ni les fonctions système en `A`.

## Conséquences

Il faut Windows 10 1903 ou plus récent ; avant, le manifeste est ignoré et le comportement reste l'ancien. Un nouvel exécutable
qui appelle le cœur doit inclure le manifeste.
