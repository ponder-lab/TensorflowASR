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
#                                                eval_list pointing at those lists, num_epochs 10, and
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
# Bounded: 20 training speakers (S0002-S0021) and 1 dev speaker (S0724), ten epochs. The full corpus is
# 340 training speakers. test_chunk_asr.py needs a model trained enough that its feature_pick selects
# frames: after one epoch over 5 speakers it selected none, and after five epochs over these 20 a run
# under the harness's seed selected none on all three arms. Ten epochs passed every run tried (12, two
# of them under that seed).
# Idempotent: an extracted speaker, the lists and chunk_conformerS.yml are kept and not redone;
# am_data.yml is rewritten, the same each time, so a changed bound reaches an existing one.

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
{
	sed -e "s#^  train_list: .*#  train_list: '$AISHELL_DIR/train_list.txt'#" \
		-e "s#^  eval_list: .*#  eval_list: '$AISHELL_DIR/dev_list.txt'#" \
		-e "s#^  num_epochs: .*#  num_epochs: 10#" \
		-e "/^inp_config:/,/^tar_config:/ s#dict/pinyin.txt#dict/phone.txt#" \
		asr/configs/chunk_data.yml > chunk_conformer-logs/am_data.yml.tmp
	mv chunk_conformer-logs/am_data.yml.tmp chunk_conformer-logs/am_data.yml
}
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

# train_punc.py trains its punctuation transformer against features from Google's Chinese BERT-Base
# (chinese_L-12_H-768_A-12, the `zh-bert-crf` asset's archive), on sentences from the Leipzig Corpora
# Collection's zho-cn_web_2015_10K (the `leipzig-zho` asset). Its data loader silently drops every
# sentence holding a character outside its vocabularies (punc_recover/configs/dict/lm_tokens_ch.txt and
# lm_tokens_bd.txt) and then yields a batch short of batch_size, which the dataset rejects, so the lists
# hold only the 1,079 sentences that pass: the last 160 for evaluation, the rest for training.
# punc-logs/data.yml is punc_recover/configs/data.yml with those lists, the checkpoint's paths, the
# optimizer keys PuncTrainer.compile reads (lr, beta1, beta2; shipped: learning_rate, beta_1, beta_2)
# and the outdir punc-logs/out, which train_punc.py resumes from (runs.sh FRESH_DIRS). Bounded: 1 epoch
# (shipped: 200), i.e. 919 // 32 = 28 steps, which the trainer runs in chunks of 12 until it passes, 36.
ZH_BERT_ZIP="${ZH_BERT_ZIP:-$HOME/.cache/python-subjects/assets/zh-bert-crf/chinese_L-12_H-768_A-12.zip}"
LEIPZIG_DIR="${LEIPZIG_DIR:-$HOME/.cache/python-subjects/assets/leipzig-zho}"
mkdir -p punc-logs
[[ -s punc-logs/chinese_L-12_H-768_A-12/bert_model.ckpt.index ]] || "${PYTHON:-python3}" -c \
	'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$ZH_BERT_ZIP" punc-logs
if [[ ! -s punc-logs/data.yml ]]; then
	[[ -s $LEIPZIG_DIR/zho-cn_web_2015_10K/zho-cn_web_2015_10K-sentences.txt ]] \
		|| tar -xzf "$LEIPZIG_DIR/zho-cn_web_2015_10K.tar.gz" -C "$LEIPZIG_DIR"
	"${PYTHON:-python3}" - "$LEIPZIG_DIR/zho-cn_web_2015_10K/zho-cn_web_2015_10K-sentences.txt" <<'PY'
import sys, yaml
vocab = {l.strip() for f in ("lm_tokens_ch.txt", "lm_tokens_bd.txt")
         for l in open(f"punc_recover/configs/dict/{f}", encoding="utf-8") if l.strip()}
sentences = [l.split("\t", 1)[1].strip() for l in open(sys.argv[1], encoding="utf-8")]
kept = [s for s in sentences if s and all(c in vocab for c in s)]
assert len(kept) == 1079, len(kept)
open("punc-logs/train.list", "w", encoding="utf-8").write("\n".join(kept[:-160]) + "\n")
open("punc-logs/eval.list", "w", encoding="utf-8").write("\n".join(kept[-160:]) + "\n")
c = yaml.safe_load(open("punc_recover/configs/data.yml", encoding="utf-8"))
o = c["optimizer_config"]
c["optimizer_config"] = {"lr": o["learning_rate"], "beta1": o["beta_1"], "beta2": o["beta_2"], "epsilon": o["epsilon"]}
c["running_config"].update(train_list="./punc-logs/train.list", eval_list="./punc-logs/eval.list",
                           num_epochs=1, outdir="./punc-logs/out")
b = "./punc-logs/chinese_L-12_H-768_A-12"
c["bert"] = {"config_json": f"{b}/bert_config.json", "bert_ckpt": f"{b}/bert_model.ckpt", "bert_vocab": f"{b}/vocab.txt"}
yaml.safe_dump(c, open("punc-logs/data.yml.tmp", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
PY
	mv punc-logs/data.yml.tmp punc-logs/data.yml
fi
