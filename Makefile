.PHONY: train evaluate test

CONFIG ?= configs/reward_v1_baseline.yaml

train:
	python -m rl_reward_lab.train --config $(CONFIG)

evaluate:
	python -m rl_reward_lab.evaluate --config $(CONFIG)

test:
	pytest