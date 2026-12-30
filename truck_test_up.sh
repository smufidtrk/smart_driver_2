#!/bin/sh
# 3 sessions x 2 power levels x 5 runs = 30 runs. Run it on the laptop: sh truck_test.sh
# If it stops, fix the cause and start it again: finished runs are skipped.
GW=${GW:-root@172.16.22.147}; SSHPORT=${SSHPORT:-22}; RUNS=${RUNS:-5}; POLL=${POLL:-20}; GAP=${GAP:-120}
SCRIPT=/opt/sm4/rawlive_runs3.sh
OUT=/mnt/data/rawlive_out
RAW=/mnt/data/trkapp/smart_driver_raw_live
BOXES=/mnt/data/trkapp/smart_driver_boxes.json
TOP=$PWD/truck_test_labels_up

g()    { ssh ${KEY:+-i "$KEY"} -p "$SSHPORT" -o BatchMode=yes -o ConnectTimeout=15 "$GW" "$@" </dev/null; }
say()  { echo "[$(date +%T)] $*"; }
stop() { say "STOP: $*"; exit 1; }
sum()  { { sha256sum "$1" 2>/dev/null || shasum -a 256 "$1"; } | cut -c1-64; }
pack() {   # $1 = folder name, makes $1.zip and tests it
    rm -f "$1.zip"
    if command -v zip >/dev/null; then zip -qr "$1.zip" "$1"
    else powershell.exe -NoProfile -Command "Compress-Archive -Path '$1' -DestinationPath '$1.zip'"; fi
    unzip -tq "$1.zip" >/dev/null
}

one() {    # one run: $1 session, $2 power, $3 name. 0 = good, 1 = bad
    [ -z "$RAN" ] || { say "waiting $GAP s before the next run"; sleep "$GAP"; }
    RAN=1; R=$OUT/$3; T0=$(date '+%F %T'); say "$3 started (about 6 minutes)"
    # started in the background on the gateway, so a lost connection does not hurt the run
    g "mkdir -p $R; test -e $R/screen.txt || OUTDIR=$R nohup sh -c 'sh $SCRIPT 1 160 $2 2 sm $1 go; echo EXIT' >$R/screen.txt 2>&1 </dev/null &"
    n=0
    until g "grep -q ^EXIT $R/screen.txt" 2>/dev/null; do
        n=$((n + 1)); [ $n -le 60 ] || stop "$3 did not finish in time. Look at $R/screen.txt on the gateway."
        sleep "$POLL"
    done
    rm -rf "./$3"; mkdir "$3" || stop "cannot write here"
    g "cat $R/screen.txt" > "$3/screen.txt"
    F=$(g "ls $R/*.tar.gz" 2>/dev/null | tail -1)
    [ -n "$F" ] || { cat "$3/screen.txt"; g "mv $R/screen.txt $R/failed_$(date +%H%M%S).txt"; stop "$3 gave no data file. Read the text above."; }
    g "cat $F" > "$3.tar.gz"
    [ "$(sum "$3.tar.gz")" = "$(g "sha256sum $F" | cut -c1-64)" ] || stop "$3: the download is damaged. Start again; nothing was deleted."
    tar xzf "$3.tar.gz" -C "$3" --strip-components=1 || stop "$3: cannot unpack"

    S=$3/screen.txt; res=GOOD; HALT=$(grep 'STOP:' "$S" | head -1)
    linked=$(grep -o '[0-9]* of [0-9]* Zircon(s) linked' "$S" | tail -1 | cut -d' ' -f1)
    reads=$(grep -o '[0-9]* read(s) from' "$S" | tail -1 | cut -d' ' -f1)
    weak=$(grep -c 'few or no reads' "$S")
    [ -z "$HALT" ] && [ "$linked" = 18 ] && grep -q 'done (time)' "$S" && grep -q 'OK, all 18 Zircons sent data' "$S" || res=BAD
    printf 'run: %s\nsession: %s\npower: %s dBm\nstarted: %s\nresult: %s\nlinked: %s of 18\nreads: %s\nZircons with a weak port: %s\n' \
        "$3" "$1" "$2" "$T0" "$res" "$linked" "$reads" "$weak" > "$3/run_info.txt"
    pack "$3" || stop "$3: the zip failed. Nothing was deleted on the gateway."

    # the zip is safe: delete only this run's files on the gateway
    L=$(tar tzf "$3.tar.gz" | sed 's/.*\///' | grep '^raw_live_[A-Za-z0-9_-]*\.json[a-z.]*$' | tr '\n' ' ')
    g "cd $RAW && rm -f -- $L; rm -f $R/*.tar.gz $R/*.txt; rmdir $R" || say "note: clean-up of $3 on the gateway was not complete"
    rm -rf "./$3" "./$3.tar.gz"
    echo "$3,$1,$2,$T0,$res,$linked,$reads,$weak" >> "$TOP/results.csv"
    say "$3 $res: $linked of 18 linked, $reads reads, $weak Zircon(s) with a weak port"
    [ $res = GOOD ]
}

mkdir -p "$TOP" && cd "$TOP" || exit 1
g true || stop "cannot log in to $GW with a key"
[ "$(g "grep -o '\"mac\"' $BOXES | wc -l" | tr -d ' ')" = 18 ] || stop "the box file does not have 18 Zircons: is this the right gateway?"
B=$(g "sha256sum $BOXES" | cut -c1-64)
[ -s box_file.txt ] || echo "$B" > box_file.txt
[ "$(cat box_file.txt)" = "$B" ] || stop "the box file changed since the first run. Ask before going on."
[ -s results.csv ] || echo "name,session,power_dBm,started,result,linked,reads,weak_zircons" > results.csv

r=1
while [ $r -le "$RUNS" ]; do          # every round does all 6 settings, so they stay comparable
    for s in s1 s0 split; do for p in 25 27; do
        D=$(echo $s | tr s S)_${p}dBm; N=${D}_run$r
        [ $s = split ] && { D=split_${p}dBm; N=${D}_run$r; }
        mkdir -p "$TOP/$D"; cd "$TOP/$D" || exit 1
        [ -s "$N.zip" ] && [ ! -d "$N" ] && continue
        one $s $p "$N" && continue
        B=${N}_BAD_$(date +%H%M%S).zip; mv "$N.zip" "$B"; [ -z "$HALT" ] || stop "$N: $HALT"
        say "$N was bad, doing it once more"
        one $s $p "$N" || { mv "$N.zip" "${N}_BAD_$(date +%H%M%S).zip"; stop "$N was bad twice. Check power and links first."; }
    done; done
    r=$((r + 1))
done
say "ALL 30 RUNS DONE. Send the whole folder: $TOP"
