# 0056. Garder les allocations par lot d'experts et le niveau C++23 sur le chemin processeur

- **Statut** : proposée
- **Date** : 2026-12-21
- **Tickets et PR liés** : #207

## Contexte

#207 demande de mesurer les allocations et la contention autour des lots d'experts, d'essayer un SIMD portable pour les
blocs quantifiés et les nouveautés de C++26, et de ne garder que les variantes justifiées sans relever le niveau de langage
exigé.

**Allocations.** Une bibliothèque chargée par `LD_PRELOAD` a chronométré `malloc` et `free` pendant une génération du
modèle réel en processeur seul (NemoChonk Nano, 12 threads, drafter actif, 26 jetons de prompt et 24 générés) : 2,3 millions
d'appels, chargement compris, et 0,29 s passées dedans, cumulées sur tous les threads, pour une course de 12 s dont 7,5 s de
lecture et de génération. Les défauts de page des grands blocs ne sont pas comptés.

**SIMD.** Les noyaux GGUF (Q8_0, Q6_K, Q4_K) ont déjà des chemins AVX2, AVX-512 et NEON aux mêmes bits, et W4A8 un chemin
NEON. Le noyau MXFP4 flottant n'a qu'AVX2 et le C++ simple.

**C++26.** Avec GCC 16.1, `aligned_accessor` et les dispositions paddées (`__cpp_lib_submdspan`) ne sont disponibles qu'en
`-std=c++26` ; `__cpp_lib_senders` et `__cpp_lib_simd` ne sont définis ni en C++23 ni en C++26.

## Décision

Nous ne réutilisons pas davantage les tampons des lots d'experts et nous n'adoptons rien de C++26.

## Alternatives écartées

- **Tampons réutilisés ou arènes par lot** : au mieux quelques pour cent d'après la mesure ci-dessus, pour des durées de vie
  de plus à tenir entre threads.
- **Accesseurs et dispositions de C++26** : ils relèveraient le niveau exigé.
- **Adaptateurs sender/receiver** : la bibliothèque standard essayée ne les fournit pas, et une dépendance se discute d'abord
  dans un ticket.

## Conséquences

La mesure des allocations est courte, sur une machine, sans charge GPU concurrente. Restent ouverts pour #207 : un chemin
NEON pour le noyau MXFP4, qui demande une machine ARM pour être mesuré, les mesures en charge mixte, et la comparaison des
senders aux tickets quand une implémentation sera disponible.
