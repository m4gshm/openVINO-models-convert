call agent-dev.bat ^
 --model Qwen3.6-35B-A3B-int4-sym-g128-awq ^
 --draft_model Qwen3.6-35B-A3B-dflash2-int4-sym-g128 ^
 --dflash_mode on ^
 --detect_cycled_tool_call on ^
 --pipe VLM ^
 --kv_cache_precision u8 ^
 --generate_config_file .config/generate_config_no_sample.json ^
 --scheduler_config_file .config/scheduler_config.json
