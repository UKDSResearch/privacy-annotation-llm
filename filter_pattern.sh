# Marital Status
uv run python classify_privacy_concept.py ./data/ukds_corpus/ ./out_marital --prompt-file prompts/marital_prompt.txt --model gemma4:31b --workers 4 --think off \
  --prefilter \
  --prefilter-pattern-1 'marital|martial|marsta|civil[\s_-]?status|partnership|relationship|conjugal|matrimonial|union|domestic' \
  --prefilter-pattern-2 'married|never[\s_-]married|single|divorced|widow|separated|civil[\s_-]partner|cohabit|civil'
  