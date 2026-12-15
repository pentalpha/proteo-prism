HOST="data/"
REMOTE="npad:~/scratch/proteo-prism/data"

rsync -zz -zarv --prune-empty-dirs \
    --exclude="data/pddb2/esm*.parquet" --exclude="esm*.parquet" \
    --exclude="up.sh" --exclude="*.pyc" \
    --exclude=".git/*" --exclude="*.log" --exclude="*.log.*" \
    "$HOST" "$REMOTE"

#send project guidelines
GUIDE_MD="knowledgebase/project_guidelines.md"
GUIDE_DEST="npad:~/software/proteo-prism/knowledgebase/project_guidelines.md"
rsync -avz "$GUIDE_MD" "$GUIDE_DEST"

IA_TOOL_DIR="external_tools/InformationAccretion/"
IA_TOOL_DEST="npad:~/software/proteo-prism/external_tools/InformationAccretion"
rsync -zz -zarv --prune-empty-dirs \
    --exclude="*.pyc" --exclude=".git/*" --exclude="*.log" \
    "$IA_TOOL_DIR" "$IA_TOOL_DEST"