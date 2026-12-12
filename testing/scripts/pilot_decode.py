"""Greedy MLX decoding shared by the local and Scholar pilot runners."""


def greedy_batch(model, tokenizer, prompts, limits, batch_size):
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler

    generator = BatchGenerator(
        model, sampler=make_sampler(temp=0),
        stop_tokens=[[token] for token in tokenizer.eos_token_ids],
        completion_batch_size=batch_size, prefill_batch_size=min(batch_size, 4),
        prefill_step_size=512,
    )
    ids = generator.insert(prompts, max_tokens=limits)
    tokens, results = {uid: [] for uid in ids}, {}
    try:
        while responses := generator.next_generated():
            for response in responses:
                uid = response.uid
                if response.finish_reason != "stop":
                    tokens[uid].append(response.token)
                if response.finish_reason:
                    results[uid] = (tokens[uid], response.finish_reason)
    finally:
        generator.close()
    return [results[uid] for uid in ids]
