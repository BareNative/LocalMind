# 0041. Garder un budget inconnu comme tel, et le vérifier par une réservation bornée

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #194, #196

## Contexte

Sans `VK_EXT_memory_budget`, rien ne dit ce qui reste de la mémoire d'un adaptateur. Les moteurs supposaient alors 8 Gio,
plus que certaines cartes n'ont, et un budget connu mais épuisé retombait sur la même supposition. Le plan, lui, comptait la
carte entière. Les tampons de transfert et les instantanés de l'état récurrent sortaient de marges sans être nommés.

## Décision

- Un budget que le pilote ne donne pas reste inconnu. Le moteur alloue la mémoire par blocs, jusqu'à 8 Gio au plus, les
  rend, et place les poids dans ce qu'il a obtenu. Un bloc refusé est réduit de moitié, jamais sous 16 Mio.
- Un budget connu et nul est nul.
- Le plan ne compte pas plus de 8 Gio d'une carte dont rien ne dit ce qui est pris, et le signale.
- Le plan nomme ce que LocalMind alloue en plus des poids : les tampons de transfert (les tailles mêmes du backend),
  l'instantané de l'état récurrent et, avec la tête MTP, son journal. La marge du pilote est diminuée d'autant.
- En mémoire unifiée, tout est pris d'une seule réserve : chaque allocation réelle y est comptée une fois.

## Alternatives écartées

- **Garder les 8 Gio supposés** : un plan irréalisable ne se découvre qu'à l'échec d'une allocation.
- **Allouer sans borne jusqu'au refus** : sous Windows et macOS le pilote accepte plus qu'il ne tient et pagine.

## Conséquences

L'ouverture d'une carte sans budget coûte une série d'allocations. Une allocation acceptée ne prouve pas que les pages
tiennent : la borne reste une prudence. Le plan actuel ne réplique pas d'experts ; un placement qui le fera (#205) comptera
chaque copie.
