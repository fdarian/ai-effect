import { Experimental_DecisionMockModelV4 as MockDecisionModelV4 } from 'ai/test';
import { Context, Effect, Fiber } from 'effect';
import { describe, expect, expectTypeOf, test } from 'vitest';
import { Ai } from '#src/ai.ts';
import { AiError, UnknownError } from '#src/ai-error.ts';
import { experimental_decide } from '#src/decide.ts';
import {
	attributesOf,
	makeTestTracer,
	spanNamed,
} from '#src/internal/test-tracer.ts';

const makeModel = () =>
	new MockDecisionModelV4({
		provider: 'fastino.decision',
		modelId: 'decide-test',
		supportedQuestionTypes: ['boolean'],
		doDecide: async () => ({
			answers: { include: { type: 'boolean', probability: 0.8 } },
			usage: { inputTokens: 12, outputTokens: 0, totalTokens: 12 },
			warnings: [],
			response: { id: 'dec-1', modelId: 'decide-resp' },
		}),
	});

const questions = {
	include: { type: 'boolean', instructions: 'Is this post relevant?' },
} as const;

describe('experimental_decide', () => {
	test('returns the typed answers and usage', () =>
		Effect.gen(function* () {
			const result = yield* experimental_decide({
				model: makeModel(),
				state: 'a post about cats',
				questions,
			});

			expect(result.answers.include.probability).toBe(0.8);
			expect(result.usage.inputTokens).toBe(12);
		}).pipe(Effect.provide(Ai.layer), Effect.runPromise));

	test('runs Effect callbacks with services from the call-site context', () => {
		class Dep extends Context.Service<Dep, { value: string }>()('Dep') {}
		const seen: string[] = [];

		return Effect.gen(function* () {
			yield* experimental_decide({
				model: makeModel(),
				state: 'a post about cats',
				questions,
				onStart: () =>
					Effect.gen(function* () {
						const dep = yield* Dep;
						seen.push(`start:${dep.value}`);
					}),
				onEnd: (event) =>
					Effect.gen(function* () {
						const dep = yield* Dep;
						seen.push(`end:${dep.value}:${event.usage.inputTokens}`);
					}),
			});

			expect(seen).toEqual(['start:dep', 'end:dep:12']);
		}).pipe(
			Effect.provideService(Dep, { value: 'dep' }),
			Effect.provide(Ai.layer),
			Effect.runPromise,
		);
	});

	test('surfaces errors as AiError', () =>
		Effect.gen(function* () {
			const model = new MockDecisionModelV4({
				supportedQuestionTypes: ['boolean'],
				doDecide: async () => {
					throw new Error('API error');
				},
			});

			const result = yield* experimental_decide({
				model,
				state: 'a post about cats',
				questions,
				maxRetries: 0,
			}).pipe(Effect.flip);

			expect(result).toBeInstanceOf(AiError);
			expect(result.method).toBe('decide');
			expect(result.message).toBe('decide: API error');
			expect(result.reason).toBeInstanceOf(UnknownError);
			expect((result.reason.cause as Error).message).toBe('API error');
		}).pipe(Effect.provide(Ai.layer), Effect.runPromise));

	test('records a client span with usage and response attributes', () => {
		const tracer = makeTestTracer();

		return Effect.gen(function* () {
			yield* experimental_decide({
				model: makeModel(),
				state: 'a post about cats',
				questions,
			});

			const span = spanNamed(tracer.spans, 'decide decide-test');
			expect(span.kind).toBe('client');
			expect(attributesOf(span)).toEqual({
				'gen_ai.operation.name': 'decide',
				'gen_ai.provider.name': 'fastino.decision',
				'gen_ai.request.model': 'decide-test',
				'gen_ai.response.id': 'dec-1',
				'gen_ai.response.model': 'decide-resp',
				'gen_ai.usage.input_tokens': 12,
				'gen_ai.usage.output_tokens': 0,
			});
		}).pipe(
			Effect.provide(tracer.layer),
			Effect.provide(Ai.layer),
			Effect.runPromise,
		);
	});
});

describe('experimental_decide interruption', () => {
	const makeHangingModel = (received: { signal?: AbortSignal }) =>
		new MockDecisionModelV4({
			supportedQuestionTypes: ['boolean'],
			doDecide: (options) => {
				received.signal = options.abortSignal;
				return new Promise(() => {});
			},
		});

	test('interrupting aborts the signal passed to the model', () => {
		const received: { signal?: AbortSignal } = {};

		return Effect.gen(function* () {
			const fiber = yield* experimental_decide({
				model: makeHangingModel(received),
				state: 'a post about cats',
				questions,
			}).pipe(Effect.forkChild);
			yield* Effect.sleep('10 millis');

			expect(received.signal?.aborted).toBe(false);

			yield* Fiber.interrupt(fiber);
			expect(received.signal?.aborted).toBe(true);
		}).pipe(Effect.provide(Ai.layer), Effect.runPromise);
	});

	test('aborts when the user signal aborts', () => {
		const received: { signal?: AbortSignal } = {};
		const userController = new AbortController();

		return Effect.gen(function* () {
			const fiber = yield* experimental_decide({
				model: makeHangingModel(received),
				state: 'a post about cats',
				questions,
				abortSignal: userController.signal,
			}).pipe(Effect.forkChild);
			yield* Effect.sleep('10 millis');

			expect(received.signal?.aborted).toBe(false);
			userController.abort();
			expect(received.signal?.aborted).toBe(true);

			yield* Fiber.interrupt(fiber);
		}).pipe(Effect.provide(Ai.layer), Effect.runPromise);
	});
});

describe('type-level regressions', () => {
	test('infers the answer type per question', () => {
		const program = experimental_decide({
			model: makeModel(),
			state: 'a post about cats',
			questions: {
				include: { type: 'boolean', instructions: 'Relevant?' },
				tone: {
					type: 'choice',
					instructions: 'Which tone?',
					criteria: { formal: 'Formal', casual: 'Casual' },
				},
			},
		});
		type Result = Effect.Success<typeof program>;
		expectTypeOf<Result['answers']['include']>().toEqualTypeOf<{
			type: 'boolean';
			probability: number;
		}>();
		expectTypeOf<Result['answers']['tone']['choice']>().toEqualTypeOf<
			'formal' | 'casual'
		>();
	});

	test('infers RUNTIME_CONTEXT from `runtimeContext`', () => {
		const program = experimental_decide({
			model: makeModel(),
			state: 'a post about cats',
			questions,
			runtimeContext: { userId: 'x' },
			onStart: (event) => {
				expectTypeOf(event.runtimeContext).toEqualTypeOf<{
					userId: string;
				}>();
				return Effect.void;
			},
		});
		expectTypeOf<Effect.Services<typeof program>>().toEqualTypeOf<Ai>();
	});

	test('infers R from a callback requiring a service', () => {
		class Dep extends Context.Service<Dep, { value: string }>()('Dep') {}

		const program = experimental_decide({
			model: makeModel(),
			state: 'a post about cats',
			questions,
			onEnd: () =>
				Effect.gen(function* () {
					yield* Dep;
				}),
		});
		expectTypeOf<Effect.Services<typeof program>>().toEqualTypeOf<Ai | Dep>();
	});
});
