#!/bin/bash
#
# Prepares a bounded AISHELL-1 subset for train_asr.py's chunk conformer and writes the configs that
# train_asr.py and test_chunk_asr.py read. Run from the project root.
#
# Input: data_aishell.tgz from https://www.openslr.org/33 in $AISHELL_DIR.
# Outputs:
#   $AISHELL_DIR/data_aishell/transcript/        the transcripts, extracted
#   $AISHELL_DIR/data_aishell/wav/{train,dev}/<speaker>/*.wav   the speakers below, extracted
#   $AISHELL_DIR/train_list.txt, dev_list.txt    "<wav path>\t<transcript>" for each extracted
#                                                utterance that has a transcript (README, Usage 1),
#                                                the transcript's word spaces removed
#   chunk_conformer-logs/am_data.yml             asr/configs/chunk_data.yml with train_list and
#                                                eval_list pointing at those lists, num_epochs 5, and
#                                                inp_config's vocabulary dict/phone.txt: the loader
#                                                maps each transcript's pinyin to phones through
#                                                pinyin_map (dict/pinyin2phone.map), and the shipped
#                                                dict/pinyin.txt holds no phones, so every
#                                                utterance was skipped
#   $AISHELL_DIR/vad_dev_list.txt                the dev list's wav paths alone, for train_vad.py
#   vad-logs/am_data.yml                         vad/configs/am_data.yml, bounded (see below)
#   chunk_conformer-logs/chunk_conformerS.yml    asr/configs/chunk_conformerS.yml, unchanged
# chunk_conformer-logs/ is where train_asr.py saves its checkpoint (all-ckpt/) and where
# test_chunk_asr.py reads its configs and that checkpoint; it is in this project's .gitignore.
#
# Bounded: 20 training speakers (S0002-S0021) and 1 dev speaker (S0724), five epochs. The full corpus is
# 340 training speakers. test_chunk_asr.py needs a model trained enough that its feature_pick selects
# frames: after one epoch over 5 speakers it selected none.
# Idempotent: an extracted speaker, the lists and the configs are kept and not redone.

set -euo pipefail

AISHELL_DIR="${AISHELL_DIR:-$HOME/.cache/python-subjects/assets/aishell}"
TRAIN_SPEAKERS="S0002 S0003 S0004 S0005 S0006 S0007 S0008 S0009 S0010 S0011 S0012 S0013 S0014 S0015 S0016 S0017 S0018 S0019 S0020 S0021"
DEV_SPEAKERS="S0724"
D="$AISHELL_DIR/data_aishell"

members=(data_aishell/transcript/aishell_transcript_v0.8.txt)
for s in $TRAIN_SPEAKERS $DEV_SPEAKERS; do members+=("data_aishell/wav/$s.tar.gz"); done
missing=()
for m in "${members[@]}"; do [[ -s $AISHELL_DIR/$m ]] || missing+=("$m"); done
(( ${#missing[@]} == 0 )) || tar -xzf "$AISHELL_DIR/data_aishell.tgz" -C "$AISHELL_DIR" "${missing[@]}"

for s in $TRAIN_SPEAKERS $DEV_SPEAKERS; do
	ls "$D"/wav/*/"$s"/*.wav > /dev/null 2>&1 || tar -xzf "$D/wav/$s.tar.gz" -C "$D/wav"
done

write_list() {   # <out> <split> <speakers...>
	local out=$1 split=$2; shift 2
	[[ -s $out ]] && return 0
	local pat; pat=$(printf '%s|' "$@"); pat="${pat%|}"
	awk -v d="$D/wav/$split" -v pat="^BAC009($pat)W" '
		FNR == NR { if ($1 ~ pat) { u = $1; $1 = ""; gsub(/ /, ""); t[u] = $0 } next }
		{ u = $0; sub(/.*\//, "", u); sub(/\.wav$/, "", u); if (u in t) print $0 "\t" t[u] }
	' "$D/transcript/aishell_transcript_v0.8.txt" <(ls "$D/wav/$split"/S*/*.wav | sort) > "$out.tmp"
	mv "$out.tmp" "$out"
}
write_list "$AISHELL_DIR/train_list.txt" train $TRAIN_SPEAKERS
write_list "$AISHELL_DIR/dev_list.txt" dev $DEV_SPEAKERS

mkdir -p chunk_conformer-logs
if [[ ! -s chunk_conformer-logs/am_data.yml ]]; then
	sed -e "s#^  train_list: .*#  train_list: '$AISHELL_DIR/train_list.txt'#" \
		-e "s#^  eval_list: .*#  eval_list: '$AISHELL_DIR/dev_list.txt'#" \
		-e "s#^  num_epochs: .*#  num_epochs: 5#" \
		-e "/^inp_config:/,/^tar_config:/ s#dict/pinyin.txt#dict/phone.txt#" \
		asr/configs/chunk_data.yml > chunk_conformer-logs/am_data.yml.tmp
	mv chunk_conformer-logs/am_data.yml.tmp chunk_conformer-logs/am_data.yml
fi
[[ -s chunk_conformer-logs/chunk_conformerS.yml ]] || cp asr/configs/chunk_conformerS.yml chunk_conformer-logs/

# train_vad.py reads a plain list of wav paths. It trains and evaluates on the dev speaker's wavs, and
# writes its checkpoints under vad-logs/streaming-logs, which it resumes from (runs.sh FRESH_DIRS). Its
# config is vad/configs/am_data.yml with those lists and the outdir, and bounded: num_epochs 2, i.e.
# 2 x (354 // 4) = 176 training steps (each sample joins 2-5 wavs, so its own epoch counter runs ahead),
# with evaluation and a checkpoint every 50 steps (shipped: 10 epochs, every 500 steps). Training stops
# at the first 50-step boundary past the total, 200.
[[ -s $AISHELL_DIR/vad_dev_list.txt ]] || { cut -f1 "$AISHELL_DIR/dev_list.txt" > "$AISHELL_DIR/vad_dev_list.txt.tmp" \
	&& mv "$AISHELL_DIR/vad_dev_list.txt.tmp" "$AISHELL_DIR/vad_dev_list.txt"; }
mkdir -p vad-logs
if [[ ! -s vad-logs/am_data.yml ]]; then
	sed -e "s#^  train_list: .*#  train_list: '$AISHELL_DIR/vad_dev_list.txt'#" \
		-e "s#^  eval_list: .*#  eval_list: '$AISHELL_DIR/vad_dev_list.txt'#" \
		-e "s#^  num_epochs: .*#  num_epochs: 2#" \
		-e "s#^  outdir: .*#  outdir: './vad-logs/streaming-logs'#" \
		-e "s#^  eval_interval_steps: .*#  eval_interval_steps: 50#" \
		-e "s#^  save_interval_steps: .*#  save_interval_steps: 50#" \
		vad/configs/am_data.yml > vad-logs/am_data.yml.tmp
	mv vad-logs/am_data.yml.tmp vad-logs/am_data.yml
fi
