# API interne proposée pour l’inférence

[Vue d’ensemble](README.md) · [Placement](placement.md) · [Backends](etat-de-l-art.md)

Les noms ci-dessous décrivent une cible C++23, sans engagement d’ABI. Les types des SDK restent privés aux unités d’implémentation. La façade JSON, les clients OpenAI et les formats sur disque restent compatibles.

```mermaid
flowchart TD
  E["lm.engine · ordre du modèle et sessions"] --> G["lm.compute · Program vers graphe typé"]
  H["lm.hw · identités et liens"] --> P["lm.plan · affectations et transferts"]
  G --> P
  P --> S["Ordonnanceur · files et dépendances"]
  S --> V["Exécutable Vulkan"]
  S --> N["Exécutables natifs"]
  S --> C["Tâches CPU et E/S"]
  V --> T["lm.trace et lm.bench"]
  N --> T
  C --> T
```

Le graphe est une représentation interne des opérations déjà connues du modèle. Chaque nœud déclare entrées, sorties, plages d’état lues ou modifiées, dimensions, format et règles d’arrondi. Le plan décide où s’exécutent les nœuds. L’exécutable choisit tuiles, fusions et commandes. Garder les branchements dynamiques du routeur sous forme de paramètres bornés et de segments préparés.

## Contrat minimal

Extrait indicatif. Les identifiants sont opaques et portent une génération pour détecter les réutilisations. Les types métier omis sont décrits sous l’extrait.

```cpp
struct Slice {
    BufferId buffer;
    std::uint64_t offset_bytes, size_bytes;
};
struct MatrixView {
    Slice data;
    std::optional<Slice> scales;
    Format format;
    LayoutId layout;
    std::uint64_t rows, columns, row_stride_bytes;
};
struct Ticket {
    DeviceId device;
    QueueId queue;
    std::uint64_t epoch, value;
};
struct Support {
    VariantId variant;
    NumericPolicy arithmetic;
    Requirements memory;
    Cost estimate;
};
template<class T> using Result = std::expected<T, Error>;

struct Backend {
    virtual ~Backend() = default;
    virtual Result<Support> query(const Segment&, const Constraints&) const = 0;
    virtual Result<Allocation> allocate(const Request&) = 0;
    virtual Result<Executable> prepare(const Segment&, const Support&) = 0;
    virtual Result<Ticket> submit(const Executable&, const Bindings&,
                                  std::span<const Ticket> after) = 0;
    virtual Result<Status> poll(Ticket) = 0;
    virtual Result<void> wait(Ticket, std::stop_token) = 0;
};
```

| Objet | Information et garantie |
|---|---|
| Catalogue | `enumerate()` renvoie adaptateurs physiques, moteurs disponibles, domaine mémoire, version du pilote, capacités et raisons d’indisponibilité. `open(PhysicalId, BackendId)` crée un contexte. |
| Segment et Constraints | Liste ordonnée avec arêtes, bornes de lot et contexte, types de stockage et d’accumulation, arrondis, alias permis, budget, besoin de déterminisme. Une forme hors bornes impose une nouvelle sélection. |
| Format et LayoutId | Le format fixe code, ordre des bits, dimensions de bloc et interprétation des échelles. La disposition décrit permutation, tuiles et pas des plans de codes et d’échelles. Refuser les combinaisons incohérentes. |
| Requirements et Request | Par espace mémoire, taille, alignement, pas, accès hôte, durée de vie, temporaires et persistants. Le coût précise provenance, temps de préparation, temps par appel et octets transférés. |
| Allocation et Bindings | Propriétaire RAII et vues par port, y compris les paramètres de position, tables de routage et vues hôte retenues. Une soumission réussie retient les propriétaires nécessaires et copie les descripteurs éphémères. |
| Executable | Immuable, propre au contexte. Aucun pointeur emprunté à la préparation. Les captures exigeant des adresses stables utilisent un jeu de ressources réservé par exécution simultanée. |
| Ticket et Status | `pending` ou `complete`, erreur via `unexpected`. Valeurs monotones dans une file et une époque. L’époque change après réouverture. Aucun ordre numérique entre files. |
| Error | Code, phase, périphérique, nœud, détail natif et état de la soumission. Distinguer `unsupported`, `invalid_view`, `out_of_budget`, `cancelled`, `device_lost` et `execution_failed`. |

### Soumettre un bloc

```mermaid
sequenceDiagram
  participant E as Moteur
  participant S as Ordonnanceur
  participant D as Backend
  E->>S: segment et contraintes
  S->>D: query puis réservation et prepare
  D-->>S: exécutable réutilisable
  loop Chaque position
    E->>S: vues et position
    S->>D: submit avec dépendances
    D-->>S: ticket
    S->>S: programmer les branches indépendantes
    S->>D: poll ou wait à la jointure
    D-->>S: état terminal
    S-->>E: sorties visibles et état validé
  end
```

- **Avant préparation** — rejeter les cycles et les alias interdits. Ajouter les dépendances lecture après écriture, écriture après lecture et écriture après écriture sur les plages qui se recouvrent, y compris les stores GDP/KV. Une fusion doit préserver toutes les lectures intermédiaires observables et les arrondis.
- **Avant soumission** — vérifier origine, epoch, taille, alignement et accès de chaque vue. Un seul fil soumet par file, les interrogations peuvent être concurrentes. L’ordonnanceur traduit les tickets étrangers en attente native validée ou en tâche de relais. Une copie entre espaces est un nœud explicite avec propriétaire source et destination.
- **Après acceptation** — le backend conserve les ressources jusqu’à terminaison effective, même si le client abandonne son ticket. Une erreur après lancement partiel impose au backend de drainer ou isoler les ressources touchées. `wait` interrompu rend la main sans promettre l’arrêt du GPU. Une sortie hôte n’est publiée qu’après visibilité mémoire et succès.
- **Repli** — si `query` refuse un nœud, comparer le coût d’une coupure, copies comprises, au repli du bloc entier. Exemple pour GDP non pris en charge, garder sur CPU une plage de couches avec son état si deux passages du bus par couche dominent. Une vue invalide signale un défaut du programme et doit être remontée.

```mermaid
stateDiagram-v2
  [*] --> Reserve
  Reserve --> EnVol: submit accepté
  Reserve --> Libre: rejet avant lancement
  EnVol --> ADrainer: annulation
  EnVol --> Pret: succès visible
  EnVol --> Isole: perte du contexte
  ADrainer --> Libre: fin confirmée
  ADrainer --> Isole: perte du contexte
  Pret --> Libre: dernier lecteur terminé
  Isole --> [*]: destruction sûre du contexte
  Libre --> Reserve: nouvelle génération
```

Pour la spéculation, séparer **fin de calcul** et **validation du jeton**. Après toutes les branches, valider la longueur acceptée sur chaque propriétaire. Conserver les états précédents jusqu’à confirmation globale. En cas de refus, restaurer GDP et les zones KV modifiées selon l’[ADR 0009](../adr/0009-annuler-les-tokens-refuses-par-copie-des-memoires.md). Une annulation HTTP ne doit pas laisser une restauration en course avec la requête suivante.

## Compatibilité avec les chemins actuels

| Entrée de [lm.compute](../../src/core/Compute.cppm) | Traduction progressive |
|---|---|
| `run(span<Operation>)` | Matrices indépendantes, une liaison par entrée partagée, sortie hôte après attente. |
| `Program::upload/download` | Convertir adresses et comptes de flottants en octets vérifiés. Pour l’appel synchrone conserver la validité des pointeurs jusqu’au retour. En asynchrone exiger une vue retenue ou copier dans un anneau possédé. |
| `save/restore`, GDP, attention | Rendre explicites l’identifiant de session, la version de l’état et ses intervalles. Fixer le propriétaire par couche. |
| `submitExperts/collectExperts` | Un ticket par groupe de rangs avec génération des emplacements. Rassembler dans un tableau préalloué par rang avant mélange. |
| `matmul/attend/releaseEncoder` | Segment vision indépendant, libération après dernier ticket. Un backend de décodage peut refuser la vision. |

Conserver `run` comme adaptateur bloquant. Indexer le cache des exécutables par architecture, version du backend et pilote, identifiant matériel, empreinte du segment, géométrie bornée, disposition, politique numérique et variantes. Séparer cache de code et cache de poids transformés, ce dernier dépendant aussi du contenu du checkpoint. Invalider les captures lorsque les allocations capturées changent.

## C++ récent, par ordre d’utilité

| Piste | Usage précis | Vérification ou limite |
|---|---|---|
| C++23 · `std::expected`, `std::span`, `std::mdspan` | Erreurs de capacité, vues hôte et matrices régulières à pas. `layout_stride` compte en éléments. | Détecter la bibliothèque par macro et essai de compilation. Garder les blocs quantifiés sous une vue dédiée. Un pointeur GPU opaque reste hors du domaine de déréférencement CPU. |
| C++20/23 · `std::assume_aligned`, `std::pmr`, `std::stop_token` | Utiliser le pointeur retourné après preuve de l’alignement. Réserver les listes de rangs et commandes dans une arène par lot. Propager l’arrêt depuis la façade. | Aucun réalignement implicite. Ne réinitialiser l’arène qu’après drainage. Mesurer allocations par jeton et contention. |
| Projet C++26 · [SIMD](https://eel.is/c%2B%2Bdraft/simd) | Prototyper le décodage de blocs GGUF sur ARM et x86, queues masquées, comparaison au scalaire et à AVX2. | Détecter les noms disponibles par compilation. Préserver l’ordre des réductions et la politique FMA. Mesurer avec `LOCALMIND_NATIVE=OFF` aussi. |
| Projet C++26 · [aligned_accessor et dispositions rembourrées](https://eel.is/c%2B%2Bdraft/containers) | Encoder l’alignement prouvé d’une vue hôte et son pas. | Revalider après découpage, vérifier vectorisation dans le code produit et le coût mémoire. |
| Projet C++26 · [senders et receivers](https://eel.is/c%2B%2Bdraft/exec) | Adapter la fin d’un ticket à une opération asynchrone et joindre E/S et calcul indépendants. | Comparer au petit ordonnanceur C++23. Pas de fil bloqué par ticket, pas de dépendance ajoutée pour émuler la bibliothèque, aucun type expérimental dans la façade. |

Maintenir C++23 pour le cœur et les modules. Compiler les noyaux de SDK dans leurs unités dédiées, avec une couche privée de lancement si le compilateur du SDK ne sait pas importer les modules. Vérifier la compatibilité des objets et du runtime sur chaque chaîne avant d’activer un backend. Le standard C++ ne fournit pas à lui seul les garanties de visibilité entre files GPU.
