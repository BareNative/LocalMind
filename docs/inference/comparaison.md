# Comparer des moteurs entre eux

[Architecture](README.md) · [Protocole de mesure](mesures.md) · [Marges de qualité](qualite.md)

Le [protocole apparié](mesures.md) compare deux réglages d'un même LocalMind, de l'intérieur. Pour comparer LocalMind à un autre moteur, ou deux versions
de LocalMind, il ne reste que ce qu'un client voit : l'API d'OpenAI, que tous servent. `tools/bench/engine_pairs.py` tourne sous Linux, ne demande que Python et n'a
aucun moteur dans son code : un bras est une commande dans un fichier. La CI l'essaie sur des serveurs factices ; aucun moteur externe n'est nécessaire
pour construire ou tester LocalMind.

```sh
python3 tools/bench/engine_pairs.py run bras.json --out brut.json
python3 tools/bench/engine_pairs.py summary brut.json --reference vulkan --candidate hip --quality verdict.json --quality-by build/localmind
```

## Les bras

```json
{"arms": [{
    "name": "vulkan", "port": 9111,
    "command": ["build/localmind", "--headless", "--port", "9111", "--model", "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "--vram", "26", "--expert-ram", "26", "--device-api", "vulkan"],
    "environment": {"XDG_DATA_HOME": "donnees-vulkan"},
    "settings": {"vramGiB": 26, "expertRamGiB": 26, "deviceApi": "vulkan"},
    "checkpoint": {"repository": "mistralai/NemoChonk-Nano-95B-A7B-Preview", "revision": "…"},
    "revision": "…", "weights": "…", "precision": "…", "driver": "…"
}]}
```

Chaque bras a son dossier de données : le profil d'experts de l'un ne sert pas l'autre. `ready` dit comment savoir que le modèle est chargé, quand
`/v1/models` ne suffit pas. L'empreinte de l'exécutable et la machine sont écrites dans le fichier brut.

## Le déroulement

1. Une carte ne tient qu'un modèle : un tour démarre chaque serveur, l'interroge et l'arrête. **L'ordre s'inverse à chaque tour.** Dix tours font dix paires.
2. Le chargement et la première réponse sont notés à part (`cold`).
3. Une question courte, puis une moitié de texte de chaque longueur, non mesurées, préparent les noyaux et la mémoire.
4. Chaque prompt du [travail figé](qualite.md#le-travail) est demandé une fois, à température 0, 256 jetons au plus, juste après une question courte sans rapport.

**Aucun préfixe réutilisé.** Le serveur dit combien de jetons il avait gardés (`usage.prompt_tokens_details.cached_tokens`) : autre chose que zéro est un échec de la
mesure. S'il ne le dit pas aussi, à moins que le bras n'explique dans `noPrefixReuse` comment on le sait. Un nombre de jetons lus différent de celui du travail
est un échec : ce ne serait pas le même prompt.
Les modèles denses de LocalMind gardent le début commun du format de conversation : leurs requêtes sont donc refusées, pas mesurées. Cet outil compare des serveurs de Mistral 5 Nano.

## Les figures

| Figure | Définition |
|---|---|
| `promptTokensPerSecond` | jetons du prompt divisés par le délai du premier jeton : il est compté avec la lecture |
| `tokensPerSecond` | jetons **après** le premier, divisés par le temps du premier à la fin de la réponse |
| `gapP50Seconds`, `gapP95Seconds`, `gapP99Seconds` | écarts entre deux morceaux de texte reçus |
| `piecesPerToken`, `burstShare` | morceaux reçus par jeton, et part des écarts sous 1 ms : au-delà de 10 %, un drafter livre ses jetons par rafales, et le 95e centile ne sert plus de garde-fou |
| `peakRamBytes`, `peakVramBytes` | échantillonnés toutes les 500 ms ; la VRAM est celle de la carte, autres programmes compris (`vramBytesBefore`) |

Pour chaque prompt : la médiane de chaque bras, la médiane des rapports des paires et son intervalle à 95 % (rééchantillonnage, 10 000 tirages, graine fixe).

## Quand un moteur gagne

Pour **chaque** prompt, donc à chaque longueur et pour chaque famille de texte :

- dix paires, et la borne basse de l'intervalle au-dessus de 1, en lecture **et** en génération ;
- le premier jeton, et le 95e centile des écarts sans drafter, à moins de 5 % de plus que la référence ;
- autant de jetons générés des deux côtés ;
- le verdict `pass` des [marges de qualité](qualite.md) pour ces réglages et ces poids (`settings`, `checkpoint`), obtenu avec l'exécutable mesuré (`--quality-by`, comparé par son empreinte) ;
- des morceaux assez fins pour que les écarts entre jetons se voient (plus de 0,9 par jeton) ;
- tous les prompts du travail figé : une partie ne suffit pas ;
- aucun échec.

Sinon `summary` dit tout ce qui manque. Un gain avec d'autres réponses est annoncé comme tel (`win, with other answers`).

Les **cibles absolues** du ticket #433 sont données à part, atteintes ou non : 1 000, 1 400 et 1 600 jetons/s en lecture, 60, 90 et 100 en génération.

## Résultats

Radeon AI PRO R9700 (32 Gio), Ryzen 9 3900X, 92 Gio de RAM, Linux 7.0, Mesa 26.2.4, HIP 7.1.52801, horloges non fixées. Mistral 5 Nano ; LocalMind a 26 Gio de VRAM pour les poids et une arène de
26 Gio.

**Un premier tour, le 26 décembre 2026**, pour essayer le banc : une mesure par moteur, donc sans intervalle, et aucune conclusion à en tirer sur un vainqueur. `french-short`, 2 077 jetons :

| Moteur | Lecture (jetons/s) | Premier jeton | Génération (jetons/s) | Écarts p50 / p95 / p99 | Chargement | RAM, VRAM (pics) |
|---|---:|---:|---:|---|---:|---|
| LocalMind `bd575d5`, Vulkan | 102 | 20,4 s | 27,7 | 35 / 47 / 74 ms | 10 s | 10,1 ; 30,7 Go |
| LocalMind `bd575d5`, HIP | 48 | 43,1 s | 19,0 | 53 / 62 / 68 ms | 14 s | 38,5 ; 33,1 Go |
| Strata 0.2.38, HIP, avec son drafter | 358 | 5,8 s | 63,8 | par rafales / 47 / 60 ms | 76 s | 47,3 ; 31,1 Go |

Strata est un comparateur externe : ni son code, ni ses poids, ni son exécutable ne sont dans LocalMind. Il lit sa propre conversion du même modèle, dont la précision n'est pas celle du checkpoint
publié, et son drafter est actif : l'écart mesuré est celui des deux programmes tels qu'on les lance, pas celui de leurs seuls noyaux.

Aucune des trois cibles absolues n'est atteinte, par aucun moteur, à cette longueur, sauf les 60 jetons/s de génération par Strata.
