# 0060. Ouvrir le runtime HIP à l'exécution, et compiler ses noyaux sur la machine

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #202, #288

## Contexte

Le backend HIP (#202) ne doit rien changer pour qui n'a pas ROCm : ni la construction, ni le démarrage de l'exécutable. ROCm est
lourd, il se renouvelle vite, et chaque famille de cartes AMD a son jeu d'instructions : un noyau compilé pour `gfx1100` ne
s'exécute pas sur `gfx1201`. La taille de vague change aussi, 64 sur CDNA et 32 sur RDNA, et le runtime n'en accepte pas d'autre.

## Décision

- La construction n'a besoin que des en-têtes de HIP (licence MIT, compatible avec l'EUPL et avec une redistribution commerciale), et
  seulement avec `-DLOCALMIND_HIP=ON`. L'option est désactivée par défaut et ne vaut que sous Linux. Sans les en-têtes, elle se désactive avec un message.
- `libamdhip64` et `libhiprtc` sont ouverts par `dlopen` au premier usage, à la version majeure des en-têtes : la disposition des
  structures en dépend. L'exécutable n'est lié à aucune bibliothèque de ROCm.
- Les noyaux sont embarqués en texte et compilés par `hiprtc` pour la carte présente.
- Une table (`lm.hip`, `targetOf`) dit pour chaque famille la taille de vague, les lignes par groupe et les produits entiers. Une
  famille absente de la table est refusée par son nom.
- Tout ce qui manque donne une raison (`localmind --hip`), jamais un échec au démarrage. Les types du SDK ne sortent pas des unités
  d'implémentation.
- Une carte vue par HIP est réunie à celle que Vulkan montre par son adresse PCI (ADR 0044).

## Alternatives écartées

- **Compiler les noyaux avec `hipcc` pendant la construction** : il faudrait ROCm pour construire, et livrer un code par cible.
- **Lier `libamdhip64`** : l'exécutable ne démarrerait plus sans ROCm.
- **Redéclarer les fonctions de HIP dans LocalMind**, sans en-têtes : la disposition des structures changerait sans que rien ne le dise.
- **Interroger HIP à chaque démarrage** : ouvrir le runtime prend jusqu'à une seconde ; l'inventaire (`--probe`) ne le fait pas.

## Conséquences

La première ouverture d'une carte paie la compilation des noyaux ; le cache de `comgr` l'évite ensuite. Une version majeure
nouvelle de HIP demande de reconstruire LocalMind avec ses en-têtes. Une famille nouvelle demande une ligne dans la table, et un essai.
