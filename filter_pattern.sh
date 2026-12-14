# Marital Status
uv run python classify_privacy_concept.py ./data/ukds_corpus/ ./out_marital --prompt-file prompts/marital_prompt.txt --model gemma4:31b --workers 4 --think off \
  --prefilter \
  --prefilter-pattern-1 'marital|martial|marsta|civil[\s_-]?status|partnership|relationship|conjugal|matrimonial|union|domestic' \
  --prefilter-pattern-2 'married|never[\s_-]married|single|divorced|widow|separated|civil[\s_-]partner|cohabit|civil'

# Sex
uv run python classify_privacy_concept.py ./data/ukds_corpus/ ./out_sex --prompt-file prompts/sex_prompt.txt --model gemma4:31b --workers 4 --think off \
  --prefilter \
  --prefilter-pattern-1 'sex|male|female' \
  --prefilter-pattern-2 'male|female'

# Ethnic Group
uv run python classify_privacy_concept.py ./data/ukds_corpus/ ./out_ethnic --prompt-file prompts/ethnic_prompt.txt --model gemma4:31b --workers 4 --think off \
  --prefilter \
  --prefilter-pattern-1 'ethnic|ethnicity|race|racial|ethnic[\s_-]origin|ethnic[\s_-]group|ethnic[\s_-]background|cultural[\s_-]background|ancestry|heritage' \
  --prefilter-pattern-2 'white|black|asian|mixed|multiple|caribbean|african|indian|pakistani|bangladeshi|chinese|arab|gypsy|irish[\s_-]traveller|roma|other[\s_-]ethnic'

# Age Banded
uv run python classify_privacy_concept.py ./data/ukds_corpus/ ./out_ageband --prompt-file prompts/age_prompt.txt --model gemma4:31b --workers 4 --think off \
  --prefilter \
  --prefilter-pattern-1 'age' \
  --prefilter-pattern-2 '\d{1,2}[\s_]*(-|–|—|to|:|<)[\s_]*\d{1,2}|\d{2}[\s_]*\+|\d{2}[\s_-]plus|(and|or)[\s_-](over|older|above)|over[\s_-]\d{2}|under[\s_-]\d{1,2}|up[\s_-]to[\s_-]\d{1,2}|\d0s'

# Household Banded
uv run python classify_privacy_concept.py ./data/ukds_corpus/ ./out_hhsize_banded --prompt-file prompts/hhsize_banded_prompt.txt --model gemma4:31b --workers 4 --think off   --prefilter \
 --prefilter-pattern-1 'household|hhld|hhold|hh[\s_-]?size|hhsize|people'\
 --prefilter-pattern-2 '\d|one|two|three|four|five|six|seven|eight|nine|ten|single|alone|none'

# No. of Children in Household (banded)
uv run python classify_privacy_concept.py ./data/ukds_corpus/ ./out_nchildren_banded --prompt-file prompts/nchildren_banded_prompt.txt --model gemma4:31b --workers 4 --think off   --prefilter \
 --prefilter-pattern-1 'child|kids|dependant|dependent|nchild|numch' \
 --prefilter-pattern-2 '\d|one|two|three|four|five|six|seven|eight|nine|ten|none'

# NSSEC
uv run python classify_privacy_concept.py ./data/ukds_corpus/ ./out_nssec --prompt-file prompts/nssec_prompt.txt --model gemma4:31b --workers 4 --think off   --prefilter \
 --prefilter-pattern-1 'ns[\s_-]*sec|nssec|socio|class|occupation|categor|sec' \
 --prefilter-pattern-2 'semi[\s_-]?routine|routine|own[\s_-]account|small[\s_-]employers|supervisory|managerial|professional|intermediate|never[\s_-]worked'

# Occupation (SOC) Unflitered
uv run python classify_privacy_concept.py ./data/ukds_corpus_unfiltered/ ./out_soc --prompt-file prompts/soc_prompt.txt --model gemma4:31b --workers 4 --think off   --prefilter \
 --prefilter-pattern-1 '^[^,]*(soc[\s_-]?(90|00|10|20|1990|2000|2010|2020)|\bsoc\b|soc[\s_-]?(code|group)|occ[\s_-]?code|isco|occupation)' \
 --prefilter-pattern-2 '^'

# Industry (SIC) Unflitered
uv run python classify_privacy_concept.py ./data/ukds_corpus_unfiltered/ ./out_sic --prompt-file prompts/sic_prompt.txt --model gemma4:31b --workers 4 --think off --prefilter \
--prefilter-pattern-1 '\bsic\b|sic[\s_-]?(48|58|68|80|92|97|03|07|26|1948|1958|1968|1980|1992|1997|2003|2007|2026)|industr|\bindus\b|make or do|kind of business|type of business|business sector' \
--prefilter-pattern-2 '^'

# Highest Education Qualification (HEQ)
uv run python classify_privacy_concept.py ./data/ukds_corpus/ ./out_heq --prompt-file prompts/heq_prompt.txt --model gemma4:31b --workers 4 --think off --prefilter  \
--prefilter-pattern-1 '^(?!.*(subcode|already held|exams passed|training leads|studying for|aiming for|highest\W*\(?(btec|city|c&g|gnvq|rsa|scotvec|full nvq|level of (n|s)vq)))(?=.*(highest|qualif|hiqual|hqual|educ(ation)?[\s_-]?level|level of educ))' \ 
--prefilter-pattern-2 'qualif|gcse|o[\s-]?level|a[\s-]?level|degree|nvq|svq|rqf|isced|hnc|hnd|apprentic|higher grade|standard grade|level [1-5]|no qual'

# Household Banded Unflitered
uv run python classify_privacy_concept.py ./data/ukds_corpus_unfiltered/ ./out_hhsize_banded --prompt-file prompts/hhsize_banded_prompt.txt --model gemma4:31b --workers 4 --think off   --prefilter \
 --prefilter-pattern-1 'household|hhld|hhold|hh[\s_-]?size|hhsize|people'\
 --prefilter-pattern-2 '\d|one|two|three|four|five|six|seven|eight|nine|ten|single|alone|none'

# Age (scalar)
uv run python classify_privacy_concept.py ./data/ukds_corpus_unfiltered/ ./out_age_scalar --prompt-file prompts/age_scalar_prompt.txt --model gemma4:31b --workers 4 --think off --prefilter \
--prefilter-pattern-1 '^.{0,30}\bage\b|\bdvage|date of birth|year of birth|\bdob\b' \
--prefilter-pattern-2 '^(?!.*(band|group|grouped|left|when|first|partner|spouse|child|vehicle|age at))'

# Household size (scalar)
uv run python classify_privacy_concept.py ./data/ukds_corpus_unfiltered/ ./out_hhsize_scalar --prompt-file prompts/hhsize_scalar_prompt.txt --model gemma4:31b --workers 4 --think off --prefilter \
--prefilter-pattern-1 'household size|size of (the )?household|hh[\s_-]?size|hhsize|(number|no\.?|num|total) (of )?(people|persons|individuals|members|residents)|how many (people|persons)|persons in (the )?(household|hhold|hh)|household members|people (living )?in (your|the|this)? ?(household|home|house|accommodation)|nhhmem|numhh|hhnum|totpers|numpers|hhtot' \
--prefilter-pattern-2 '^(?!.*(adults|children|bedroom|rooms|cars|workplace|class|staff|employees))'

# Number of children (scalar)
uv run python classify_privacy_concept.py ./data/ukds_corpus_unfiltered/ ./out_nchidren_scalar --prompt-file prompts/nchildren_scalar_prompt.txt --model gemma4:31b --workers 4 --think off --prefilter \
--prefilter-pattern-1 '^.{0,40}((number|no\.?|num|n|how many|count)\W+(of\W+)?(dependent\W+|dependant\W+)?(children|child|kids|dependants|dependents)|nchild|numch|nkids|ndepch)' \
--prefilter-pattern-2 '^(?!.*(\bborn\b|ever had|elsewhere|abroad|away|care|school|class|ward|any children|whether))'

