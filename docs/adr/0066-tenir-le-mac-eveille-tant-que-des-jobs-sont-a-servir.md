# 0066. Tenir le Mac éveillé tant que des jobs macOS sont à servir

- **Statut** : proposée
- **Date** : 2026-12-22
- **Tickets et PR liés** : #324, complète l'ADR 0065

## Contexte

L'ADR 0065 lance le veilleur chaque minute et le laisse se terminer. Le Mac s'endort entre deux passages alors qu'un job attend.
GitHub renonce au bout de 40 minutes environ, et le veilleur ne regardait que les jobs encore en file : au réveil, il ne prenait
plus rien. C'est arrivé à la #238 et à d'autres pull requests le même jour.

## Décision

- **Éveillé tant qu'un job attend** : le veilleur reste en marche (`caffeinate`), regarde chaque minute et sert les jobs l'un
  après l'autre. Quand plus rien n'attend, il se termine et le Mac dort comme avant.
- **Sur batterie, seulement pendant les jobs** : le veilleur les prend aussi et tient le Mac éveillé jusqu'au dernier qu'il peut
  servir, puis la veille automatique reprend. Un job qui ne peut pas encore être pris (moins de trois minutes d'attente, autres
  systèmes en cours) ne retient le Mac que sur secteur.
- **Le plus récent d'abord, sans pause** : le Mac ne sert qu'un job à la fois, et une série de rebasages en met plus de dix en
  file. L'exécution lancée en dernier passe devant, car c'est celle que son auteur attend ; les plus anciennes suivent, reprises
  si GitHub y a renoncé.
- **Reprise des jobs abandonnés** : une exécution en échec depuis moins d'un jour est prise si l'annotation du job dit que GitHub
  n'a trouvé aucun runner, si la pull request est ouverte et si elle est toujours au même commit. Un job annulé ou en échec pour
  une autre raison n'est jamais relancé.
- **Écran allumé pendant un job** : une fenêtre native n'a pas suivi son redimensionnement dans un job exécuté pendant que le
  Mac se réveillait. Le lien avec l'écran éteint est probable, pas démontré.

## Alternatives écartées

- **Réveiller le Mac à heures fixes** (`pmset repeat`) : il faut les droits d'administration, et le Mac se réveillerait pour rien.
- **Empêcher la veille en permanence** : consomme sans raison quand rien n'attend.
- **Ne rien prendre sur batterie** : ménage la batterie, mais laisse les pull requests rouges dès que le Mac est débranché.

## Conséquences

- Un Mac déjà endormi quand le job arrive ne le voit qu'à son réveil, y compris un réveil de maintenance ; le job est alors
  repris même si GitHub y a renoncé.
- Un Mac qui sert aussi un autre dépôt (WebFront) n'exécute qu'un job à la fois : chaque veilleur tient
  `~/.macos-runner.lock` pendant que son job tourne, et seulement alors. Un veilleur qui attend ne bloque pas l'autre.
- L'écran s'allume pendant un job, même la nuit. Une longue file de jobs vide la batterie d'autant.
- Si de nouveaux jobs arrivent sans cesse, un ancien peut attendre plus d'un jour ; il faut alors le relancer à la main.
- L'annotation est un texte de GitHub, pas un état de l'API : s'il change, les jobs abandonnés ne sont plus repris, sans autre
  effet.
