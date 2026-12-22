# 0065. Donner le job macOS à un Mac local quand GitHub n'a pas de runner

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #320

## Contexte

Le job `macos-clang` attend parfois un runner macOS arm64 de GitHub pendant près d'une heure, puis échoue sans avoir commencé
(« The job was not acquired by Runner of type hosted even after multiple attempts »). La pull request est rouge sans que son
code soit en cause.

GitHub ne sait ni donner un job en file à un autre runner, ni n'annuler qu'un job d'une exécution. Et le dépôt est public : la
pull request d'un fork choisit ses `runs-on`, donc un runner local enregistré en permanence pourrait exécuter le code de
n'importe qui.

## Décision

Un Mac du projet surveille la file et prend le job quand il attend depuis trois minutes (`tools/macos-runner`).

- **Rien ne reste en mémoire** : launchd lance `serve.sh` à l'ouverture de session puis chaque minute ; le script interroge
  l'API et se termine.
- **Le même contrôle** : le script annule l'exécution, écrit `{"<exécution>": "<étiquette>"}` dans la variable de dépôt
  `LOCALMIND_MACOS_RUNNER`, et relance ce seul job. `runs-on` lit la variable ; sans elle, il demande `macos-26`. Le job garde
  son nom, son commit de fusion et sa place dans la pull request, et les résultats des autres systèmes restent.
- **Pas avant la fin des autres jobs** de l'exécution : l'annuler plus tôt perdrait leur travail. Le délai réel est donc le
  plus long des deux.
- **Un runner par job** : il est enregistré pour un seul job (configuration *just-in-time*), sous une étiquette aléatoire, et
  disparaît ensuite. Entre deux jobs, le dépôt n'a aucun runner à viser.
- **Jamais un fork** : seules les exécutions dont la branche est dans le dépôt sont prises.
- **Retour aux runners de GitHub** quand le Mac ne peut pas servir le job. Un script interrompu répare au lancement suivant.

## Alternatives écartées

- **Runner local permanent** : visible des pull requests de forks, et un processus qui attend sans fin.
- **Deux jobs, l'hébergé et le local** : celui qui n'a pas servi laisse un contrôle annulé ou en échec.
- **Un job Linux qui attend trois minutes et choisit** : il ne peut pas savoir si un runner macOS viendra sans en demander un, et
  il faudrait confier à la CI un jeton d'administration pour enregistrer le runner local.
- **Tout exécuter en local** : la CI dépendrait d'un Mac allumé.

## Conséquences

- Le job s'exécute avec le compte de l'utilisateur du Mac, dans un dossier personnel à part, mais **sans isolation** : quiconque
  peut pousser une branche sur le dépôt peut y exécuter du code. C'est la confiance déjà accordée à ces personnes, étendue à
  cette machine.
- Il utilise les paquets Homebrew du Mac sans les mettre à jour, et le contrôle de la fenêtre native en ouvre une à l'écran.
- Un Mac éteint ou en veille ne prend rien : le job reste dans la file de GitHub, comme avant.
- Une exécution dont le workflow date d'avant cette décision n'est pas prise.
- Un seul job à la fois.
