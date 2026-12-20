# Passer du diagnostic à un backend activable

[Architecture](README.md) · [API](api.md) · [Placement](placement.md)

Chaque ligne représente un lot de PR empilées vers `develop`. Séparer découverte, implémentation et activation. Les options de compilation proposées restent désactivées tant que les tests matériels correspondants manquent. Ouvrir un ticket avant chaque nouvelle dépendance.

```mermaid
flowchart LR
  A["0 · Trace de référence"] --> B["1 · Dispositifs et budgets"]
  B --> C["2 · Vues, tickets et Vulkan"]
  C --> D["3 · Metal et CUDA"]
  C --> E["4 · Deux cartes simulées puis réelles"]
  D --> F["5 · HIP, SYCL, D3D12"]
  D --> M["MLX · segments denses"]
  F --> W["WebGPU si besoin"]
  E --> G["6 · Optimisation conjointe"]
  F --> G
```

| Lot | Changement délimité | Condition de passage |
|---|---|---|
| 0 | Étendre [Trace](../../src/core/Trace.cppm), [Benchmark](../../src/core/Benchmark.cppm) et [BenchmarkRecords](../../src/core/BenchmarkRecords.cppm). Capturer une suite de routes anonymisée, sans texte ni poids. | Rejouer les décisions de cache à l’identique. Mesurer la surcharge de trace activée et désactivée. |
| 1 | Remplacer le choix précoce dans [PlannerImpl](../../src/core/PlannerImpl.cpp) par un inventaire de candidats et de liens. Importer l’ancien réglage GPU via l’indice Vulkan de la session. | Même choix possible à une carte. Un appareil vu par deux API n’augmente jamais le budget. Une ancienne mesure sans identité fiable est périmée. |
| 2 | Introduire vues vérifiées et tickets dans [Compute](../../src/core/Compute.cppm). Adapter Vulkan, d’abord avec attente immédiate, ensuite avec anneau de deux soumissions. | Même résultat à politique inchangée. Isoler l’effet de l’anneau sur le temps exposé et le pic mémoire. Conserver une tranche si deux n’aident pas. |
| 3 | Cibles CMake facultatives Metal sur macOS et CUDA sur Linux puis Windows. Porter produit dense, bloc MoE avec routage fixé, puis route dynamique, GDP et attention. | Publier la couverture par opération et forme. Une mesure de bloc ne suffit pas pour l’activation automatique. |
| 4 | Faux périphériques dans les tests, puis couches contiguës, puis experts à distance par relais hôte. Ajouter P2P par paire validée. | Comparer au meilleur plan mono-carte faisable. Si le modèle ne tenait pas, rapporter le gain de capacité séparément. |
| 5 | HIP, SYCL et D3D12 en lots indépendants. MLX et DirectML derrière la négociation de segments. WebGPU si une cible reste sans accélération satisfaisante. | L’absence de SDK laisse le CPU et les autres backends utilisables. Le diagnostic donne l’opération ou la limite à l’origine du repli. |
| 6 | Étendre [Optimise](../../src/core/Optimise.cppm) aux couples interdépendants, par exemple profondeur de file et capacité experts. Puis évaluer MTP et parallélisme tensoriel. | Comparer à l’optimisation un réglage à la fois de l’ADR 0032. Garder les préférences explicites. Nouvelle ADR avant changement de politique MTP. |

## Première campagne reproductible

**Entrées.** Utiliser les petits checkpoints de [TinyModel](../../tests/TinyModel.hpp) et [TinyDense](../../tests/TinyDense.hpp) pour les invariants. Pour les performances, employer seulement les modèles déjà présents sur une machine autorisée. Garder le même prompt tokenisé, format, graine, limite de sortie et version de poids. Faire deux campagnes, routes imposées pour isoler les mécanismes puis génération libre pour mesurer leur interaction.

| Axe | Cas minimaux proposés |
|---|---|
| Charge | Dense GGUF, NemoChonk partiellement résident, résidence complète si possible, image puis texte |
| Contexte | 128, 2 048 et 8 192 jetons dans les limites du modèle, puis limite admise. Préremplissage par 1, 8 et 32. Décodage de 128 positions imposées. |
| État | Démarrage du processus, compilation froide, réutilisation à chaud, cache experts vide puis stabilisé, changement de sujet. Consigner séparément l’état inconnu du cache système. |
| Placement | CPU, Vulkan actuel, Vulkan modifié, natif seul, deux cartes identiques, deux différentes avec relais forcé puis lien direct si possible |
| Ablations | Attente immédiate ou différée, disposition compacte ou rembourrée, une ou deux tranches, prélecture coupée ou bornée, routage fixe ou adaptatif |

Commencer par un axe à la fois. Alterner A/B et B/A dans au moins dix paires à chaud après trois échauffements, puis augmenter l’échantillon si l’intervalle reste large. Mesurer les démarrages à part. Enregistrer alimentation, température, fréquence, autres charges, version des compilateurs, options, pilote et topologie. Les sondes de meilleur débit du dépôt servent à initialiser le plan. Les latences en charge servent à le valider.

```text
requête reçue     poids prêts      prompt terminé       jeton 1       jeton 2
      |---------------|------------------|-----------------|-------------|
      |<------------ délai du premier jeton -------------->|<--- ITL --->|
                      |<-- préremplissage >|
```

- Horloge monotone hôte aux frontières de la requête et de l’émission effective. Mesurer aussi la sortie moteur avant transport. Rapporter délai initial, intervalles p50/p95, jetons utiles par seconde et pic par domaine physique. Pour MTP indiquer les émissions groupées et la durée des cycles.
- Pour chaque segment, enregistrer identifiant parent, file, octets utiles et physiques, allocation, rangs, durée CPU, attente et durée GPU. Corréler les horloges par calibration ou conserver les durées locales séparées. Ne jamais soustraire deux horodatages GPU d’origines différentes.
- Pour chaque niveau, compter demandes, succès, évictions, lectures inutiles, conversions et blocages d’admission. Distinguer VRAM locale, distante, RAM et SSD. Pour l’anneau, mesurer le temps bloqué faute de tranche libre.
- **Règle d’activation proposée** — déclarer la métrique principale avant la campagne. Pour le dialogue chaud, viser au moins 5 % de baisse de la médiane inter-jetons avec intervalle de confiance à 95 % du gain excluant zéro par rééchantillonnage des paires de requêtes. Refuser une dégradation de plus de 5 % du p95 ou du délai initial à chaud et tout dépassement du budget. Pour le préremplissage, inverser la priorité avec le délai initial. Ces seuils sont des propositions à calibrer.
- Pour une proposition MTP, mesurer `(T_brouillon + T_vérification + T_restauration) / (1 + taux_acceptation)` et comparer au temps unitaire sur les mêmes routes. Pour plusieurs propositions, remplacer le dénominateur par le nombre moyen de jetons validés par cycle.

## Conformité avant vitesse

| Scénario BDD à ajouter | Oracle et échec recherché |
|---|---|
| Tranches au bord des arènes | Tester offsets 0, 1, 4, A−1, A, tailles nulles et proches de la limite 64 bits, pas irréguliers, échelles décalées, lecture finale courte. Sentinelles avant et après. |
| Deux files simulées | Terminer les tickets dans l’ordre inverse, refuser une génération périmée, empêcher l’éviction d’un expert lu, annuler entre deux copies, injecter allocation refusée et perte de carte. |
| Même arithmétique | Comparer au CPU jeton par jeton, bit à bit, après projections, états, rangs, mélange et logits. Vérifier aussi restauration après chaque longueur acceptée. |
| Arithmétique distincte | Déclarer avant mesure les tolérances absolues et relatives par noyau selon le format. Rapporter erreurs, non-finis, premier rang divergent, marge top-2 et choix final. Désactiver la variante automatique sans seuil validé. |
| Cache adaptatif | Rejouer d’abord le même placement, puis le laisser évoluer et attribuer les divergences au premier changement de chemin, selon l’[ADR 0035](../adr/0035-generation-gloutonne-et-etat-du-cache-d-experts.md). |

CI commune sans GPU obligatoire, scénarios simulés toujours exécutés et lavapipe pour Vulkan sur Linux. Sur matériel, conserver une matrice par OS, backend, architecture et pilote. Un test sauté ne qualifie pas un backend. Conserver la possibilité de forcer CPU ou Vulkan et publier la raison du choix dans les résultats, sans changer le protocole OpenAI.
