#!/bin/bash
# Runs on this Mac the macOS job of the CI that GitHub gives no runner to (docs/adr/0065, docs/adr/0066).
# launchd starts it every minute (install.sh). It ends at once when nothing waits; otherwise it serves the jobs one after the
# other and keeps the Mac awake meanwhile. A job that cannot be served yet only keeps it awake on mains power.
# Written for the bash 3.2 of macOS. Needs gh, logged in with admin rights on the repository.
#
# The Mac serves its owner only: the pull requests they opened, whose last push and whose every commit are theirs. Who reviews
# or merges them does not matter. The repository is public, so no runner stays registered: one is made for one job, under a
# label nobody can guess, and refuses on arrival any job but the one it was made for.
set -uo pipefail

repo="${LOCALMIND_RUNNER_REPO:?the repository, owner/name}"
owner="${LOCALMIND_RUNNER_OWNER:?the GitHub login of the owner of this Mac}"
delay="${LOCALMIND_RUNNER_DELAY:-180}"          # seconds a job may wait for a hosted runner
job_name="macos-clang"
variable="LOCALMIND_MACOS_RUNNER"               # read by runs-on in ci.yml: {"<run id>": "<label>"}
prefix="localmind-macos-"
here="$(cd "$(dirname "$0")" && pwd)"
state="$here/state"                             # the run being served: "<run id> <job id> <runner id>"
skipped="$here/skipped"                         # "<run id>/<attempt>" not to look at again: not the owner's, not abandoned, or an old workflow
api="repos/$repo/actions"
mkdir -p "$here"

# One instance at a time, also when it is started by hand. The lock of a process that is gone does not count.
/usr/bin/shlock -f "$here/lock" -p $$ || exit 0
# The Mac may serve other repositories too: each watcher holds this lock while, and only while, one of its jobs runs here,
# so that one job runs at a time and a watcher that merely waits holds nobody off.
machine="$HOME/.macos-runner.lock"
borrowed=""
borrow() {
    /usr/bin/shlock -f "$machine" -p $$ || return 1
    borrowed=1
}
release() { [ -n "$borrowed" ] && rm -f "$machine"; borrowed=""; }
trap 'rm -f "$here/lock"' EXIT
[ "$(stat -f %z "$here/serve.log" 2>/dev/null || echo 0)" -gt 1000000 ] && : >"$here/serve.log"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

on_mains() { grep -q "'AC Power'" <<<"$(pmset -g batt)"; }

# The macOS job of the latest attempt of a run: "<id> <status> <conclusion> <label> <runner> <age in seconds>", "-" for what is empty.
macos_job() {
    gh api "$api/runs/$1/jobs?filter=latest&per_page=100" --jq ".jobs[] | select(.name == \"$job_name\")
        | [.id, .status, .conclusion // \"-\", ([.labels[] | select(startswith(\"$prefix\"))] + .labels)[0] // \"-\", (if (.runner_name // \"\") == \"\" then \"-\" else \"taken\" end),
           (now - (.created_at | fromdate) | floor)] | map(tostring) | join(\" \")"
}
others_running() {
    gh api "$api/runs/$1/jobs?filter=latest&per_page=100" --jq "[.jobs[] | select(.name != \"$job_name\" and .status != \"completed\")] | length"
}
# Whether GitHub gave up looking for a runner, which it only tells in words. Answers like the checks below.
abandoned() {   # abandoned <job>
    local text
    text="$(gh api "repos/$repo/check-runs/$1/annotations" --jq '.[].message')" || return 2
    grep -q "was not acquired by Runner" <<<"$text"
}
# Whether a run is still that of the head of its branch: starting an older one again would cancel the newer one.
current() {
    local branch commit
    read -r branch commit <<<"$(gh api "$api/runs/$1" --jq '"\(.head_branch) \(.head_sha)"')"
    [ -n "${commit:-}" ] && [ "$(gh api "repos/$repo/branches/$branch" --jq .commit.sha 2>/dev/null)" = "$commit" ]
}
# The variable is also the lock between Macs: it can only be created once. One left for a quarter of an hour is abandoned.
offer() {   # offer <run> <label>
    local stale
    stale="$(gh api "$api/variables/$variable" --jq '(now - (.updated_at | fromdate)) > 900' 2>/dev/null)"
    [ "$stale" = true ] && gh api -X DELETE "$api/variables/$variable" >/dev/null 2>&1
    gh api -X POST "$api/variables" -f name="$variable" -f value="{\"$1\":\"$2\"}" >/dev/null 2>&1
}
withdraw() {   # withdraw <run>: only what was offered for it; fails when it may still stand
    local value
    value="$(gh api --paginate "$api/variables?per_page=30" --jq ".variables[] | select(.name == \"$variable\") | .value")" || return 1
    case "$value" in *"\"$1\""*) gh api -X DELETE "$api/variables/$variable" >/dev/null || return 1 ;; esac
}

# Cancels a run and waits until it is over.
cancel() {
    gh api -X POST "$api/runs/$1/cancel" >/dev/null 2>&1
    local i
    for i in $(seq 1 40); do
        [ "$(gh api "$api/runs/$1" --jq .status 2>/dev/null)" = completed ] && return 0
        [ "$i" = 20 ] && gh api -X POST "$api/runs/$1/force-cancel" >/dev/null 2>&1
        sleep 3
    done
    return 1
}

# Gives back to the hosted runners a job that was not served to its end: it is started again without the variable.
give_back() {
    local id status conclusion label runner age
    withdraw "$1" || return 1
    read -r id status conclusion label runner age <<<"$(macos_job "$1")"
    [ -n "${id:-}" ] || return 1
    if [ "$status" != completed ]; then
        case "$label" in "$prefix"*) ;; *) return 0 ;; esac   # it already waits for a hosted runner, or has one
        cancel "$1" || return 1
        read -r id status conclusion label runner age <<<"$(macos_job "$1")"
    fi
    [ "$conclusion" != success ] && current "$1" || return 0
    gh api -X POST "$api/jobs/$id/rerun" >/dev/null || return 1
    log "run $1: given back to the hosted runners"
}

runner_pid=""
display_pid=""
finish() {
    [ -n "$display_pid" ] && kill "$display_pid" 2>/dev/null
    display_pid=""
    [ -f "$state" ] || { release; return; }
    local run runner
    read -r run runner <"$state"
    [ -n "$runner_pid" ] && kill -- "-$runner_pid" 2>/dev/null && wait "$runner_pid" 2>/dev/null
    runner_pid=""
    release   # only once the runner is gone: another repository may then start a job
    if give_back "$run"; then
        [ "$runner" != - ] && gh api -X DELETE "$api/runners/$runner" >/dev/null 2>&1   # gone by itself after its job
        rm -f "$state"
    fi
}
trap 'finish; rm -f "$here/lock"' EXIT
trap 'exit 1' INT TERM HUP

# The runner GitHub asks for today, checked against the digest it gives.
install_runner() {
    local file url digest
    read -r file url digest <<<"$(gh api "$api/runners/downloads" --jq '.[] | select(.os == "osx" and .architecture == "arm64") | "\(.filename) \(.download_url) \(.sha256_checksum)"')"
    [ -n "${digest:-}" ] || { log "no runner to download"; return 1; }
    [ "$(cat "$here/runner/.archive" 2>/dev/null)" = "$file" ] && return 0
    log "installing $file"
    rm -rf "$here/runner"
    mkdir -p "$here/runner"
    curl -fsSL --retry 3 -o "$here/runner.tar.gz" "$url" || return 1
    if [ "$(shasum -a 256 "$here/runner.tar.gz" | cut -d' ' -f1)" != "$digest" ]; then log "$file has another digest"; return 1; fi
    tar -xzf "$here/runner.tar.gz" -C "$here/runner" || return 1
    rm -f "$here/runner.tar.gz"
    echo "$file" >"$here/runner/.archive"
}

# The two checks below answer 0 for yes, 1 for no, and 2 when GitHub did not answer: only a no is remembered.

# Whether the workflow a run uses reads the variable. For a pull request it is the one of the merge with its base.
reads_variable() {   # reads_variable <pull request>
    local text
    text="$(gh api "repos/$repo/contents/.github/workflows/ci.yml?ref=refs/pull/$1/merge" -H "Accept: application/vnd.github.raw" 2>/dev/null)" || return 2
    grep -q "$variable" <<<"$text"
}

# Whether the pull request is open, still at this commit, and all the code a run builds is the owner's or already in develop. The run of a pull request builds the merge of its
# head with its base, which can be another branch of a stack: both are looked at.
is_owners() {   # is_owners <pull request> <commit>
    local author base open head ref own
    read -r author base open head <<<"$(gh api "repos/$repo/pulls/$1" --jq '"\(.user.login) \(.base.ref) \(.state) \(.head.sha)"' 2>/dev/null)"
    [ -n "${head:-}" ] || return 2
    [ "$author" = "$owner" ] && [ "$open" = open ] && [ "$head" = "$2" ] || return 1
    for ref in "$2" "$base"; do
        # At most 250 commits are listed: with more, the count differs and the run is not taken.
        own="$(gh api "repos/$repo/compare/develop...$ref" --jq "([.commits[] | select(.author.login == \"$owner\")] | length) == .total_commits")" || return 2
        [ "$own" = true ] || return 1
    done
}

forget() { gh api "$api/runs/$1" --jq '"\(.id)/\(.run_attempt)"' >>"$skipped"; }

serve() {   # serve <run> <"status conclusion" its job was chosen for>
    local run="$1" label config runner id status conclusion now_label taken age i
    label="$prefix$(uuidgen | tr '[:upper:]' '[:lower:]')"
    install_runner || return 1
    read -r id status conclusion now_label taken age <<<"$(macos_job "$run")"
    [ "$taken" = - ] && [ "$status $conclusion" = "$2" ] || return 0   # a hosted runner came meanwhile

    borrow || { log "run $run: another repository is using this Mac"; return 0; }
    offer "$run" "$label" || return 0   # another Mac is taking a job
    echo "$run -" >"$state"
    log "run $run: no hosted runner after $age s, taking the job here"
    cancel "$run" || { log "run $run: cannot be cancelled"; return 1; }
    read -r runner config <<<"$(gh api -X POST "$api/runners/generate-jitconfig" -f name="$label" -F runner_group_id=1 -f "labels[]=$label" \
        -f work_folder=_work --jq '"\(.runner.id) \(.encoded_jit_config)"')"
    [ -n "${config:-}" ] || { log "no runner can be registered"; return 1; }
    echo "$run $runner" >"$state"

    # Runs before the first step of whatever job arrives, with what the runner itself says of it.
    cat >"$here/accept.sh" <<HOOK
#!/bin/bash
[ "\$GITHUB_REPOSITORY" = "$repo" ] && [ "\$GITHUB_RUN_ID" = "$run" ] && [ "\$GITHUB_ACTOR" = "$owner" ] && exit 0
echo "this runner was made for run $run of $owner"
exit 1
HOOK
    chmod 700 "$here/accept.sh"

    # The job sees neither the environment of this script nor the usual home: its caches and settings stay apart. This is no
    # sandbox: it runs as the user, and is trusted because its code is theirs.
    mkdir -p "$here/home"
    rm -rf "$here/runner/_work/LocalMind" "$here/runner/_diag"
    # The window the job opens is only drawn on a display that is on. The runner itself needs nothing: the Mac is already held.
    caffeinate -u -t 5 &
    caffeinate -d -w $$ &
    display_pid=$!
    set -m   # a process group of its own, so that finish() can stop all of it
    (cd "$here/runner" && exec env -i HOME="$here/home" USER="$USER" LOGNAME="$USER" SHELL=/bin/bash LANG=en_US.UTF-8 TMPDIR="${TMPDIR:-/tmp}" \
        PATH=/opt/homebrew/bin:/opt/homebrew/sbin:/usr/bin:/bin:/usr/sbin:/sbin \
        ACTIONS_RUNNER_HOOK_JOB_STARTED="$here/accept.sh" LOCALMIND_TEST_DISCREET_WINDOW=1 \
        HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_UPGRADE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 HOMEBREW_NO_ENV_HINTS=1 \
        ./run.sh --jitconfig "$config") >"$here/runner.log" 2>&1 &
    runner_pid=$!
    set +m

    current "$run" || { log "run $run: replaced by a newer one"; return 1; }
    read -r id status conclusion now_label taken age <<<"$(macos_job "$run")"
    gh api -X POST "$api/jobs/$id/rerun" >/dev/null || return 1
    for i in $(seq 1 60); do
        sleep 5
        read -r id status conclusion now_label taken age <<<"$(macos_job "$run")"
        [ "$taken" = taken ] && [ "$now_label" = "$label" ] && break
        if [ "$status" = queued ] && [ "$now_label" != "$label" ] && [ "$i" -gt 6 ]; then
            log "run $run: its workflow does not ask for this runner"
            forget "$run"
            return 1
        fi
        kill -0 "$runner_pid" 2>/dev/null || { log "the runner stopped, see $here/runner.log"; return 1; }
    done
    withdraw "$run"   # read once: a later manual rerun asks for a hosted runner again
    [ "$taken" = taken ] || { log "run $run: the job never reached the runner"; return 1; }
    log "run $run: running here as job $id"
    while kill -0 "$runner_pid" 2>/dev/null; do
        sleep 5
    done
    runner_pid=""
    [ -n "$display_pid" ] && kill "$display_pid" 2>/dev/null
    display_pid=""
    for i in 1 2 3 4 5 6; do
        read -r id status conclusion now_label taken age <<<"$(macos_job "$run")"
        # Served to its end, whatever the result: nothing is left for finish() to repair.
        [ "$status" = completed ] && { log "run $run: $conclusion"; withdraw "$run" && rm -f "$state"; served=1; return 0; }
        sleep 5
    done
    log "run $run: the runner stopped before the end of the job"
}

# What an instance that was killed left behind.
if [ -f "$state" ]; then
    log "cleaning up after an interrupted run"
    finish
    [ -f "$state" ] && exit 1
fi
[ "${1:-}" = --clean ] && exit 0   # only that (install.sh --uninstall)

# Writes in "chosen" the job to serve, and nothing when none can be now. Answers 0 when a job of the owner waits, 1 when none
# does, 2 when GitHub did not answer. A run that failed is looked at for a day: GitHub may have given up while the Mac slept.
look() {
    local waiting=1 job status run attempt pull commit id conclusion label taken age
    : >"$here/chosen"
    for status in queued in_progress failure; do
        gh api "$api/workflows/ci.yml/runs?status=$status&per_page=100" --jq ".workflow_runs[]
            | select(.head_repository.full_name == \"$repo\" and .event == \"pull_request\" and .actor.login == \"$owner\")
            | select(.status != \"completed\" or (now - (.run_started_at | fromdate)) < 86400)
            | select(.pull_requests[0]) | \"\(.run_started_at) \(.id) \(.run_attempt) \(.pull_requests[0].number) \(.head_sha)\"" || return 2
    done >"$here/runs"
    while read -r _ run attempt pull commit; do
        grep -qx "$run/$attempt" "$skipped" 2>/dev/null && continue
        job="$(macos_job "$run")" || { waiting=0; continue; }
        read -r id status conclusion label taken age <<<"$job"
        [ -n "${age:-}" ] || continue
        case "$status $conclusion $taken" in
            "queued - -") ;;
            "completed cancelled -")
                abandoned "$id"
                case $? in
                    0) ;;
                    1) echo "$run/$attempt" >>"$skipped"; continue ;;
                    *) continue ;;
                esac ;;
            completed*) [ "$(others_running "$run")" = 0 ] && echo "$run/$attempt" >>"$skipped"; continue ;;
            *) continue ;;
        esac
        is_owners "$pull" "$commit" && reads_variable "$pull"
        case $? in
            0) waiting=0 ;;
            1) echo "$run/$attempt" >>"$skipped"; continue ;;
            *) [ "$status" = queued ] && waiting=0; continue ;;   # an ended one may never get its answer: not a reason to stay awake
        esac
        [ "$age" -ge "$delay" ] || continue
        [ "$(others_running "$run")" = 0 ] || continue   # cancelling would lose what the other systems are doing
        echo "$run $status $conclusion" >"$here/chosen"
        break
    done < <(sort -r "$here/runs")   # the latest first: it is the one its author is working on
    return $waiting
}

awake=""
failures=0
while true; do
    look
    case $? in
        0) failures=0 ;;
        1) break ;;
        *) failures=$((failures + 1)); [ "$failures" -lt 5 ] || break ;;
    esac
    read -r run status conclusion <"$here/chosen" || run=""
    [ -n "$run" ] || on_mains || break   # on battery, waiting is left to the next start by launchd
    [ -n "$awake" ] || { caffeinate -is -w $$ & awake=$!; }   # until this script ends, whatever the way
    served=""
    if [ -n "$run" ]; then
        serve "$run" "$status $conclusion"
        finish   # nothing to do when the job was served to its end
        [ -f "$state" ] && exit 1
        [ -n "$served" ] && continue   # another may be ready; after a failure, the pause keeps from insisting
    fi
    sleep 60 &
    wait $!   # not in the foreground, where a signal would wait for its end
done
exit 0
