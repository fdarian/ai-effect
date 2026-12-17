import * as AiSdk from 'ai';
import { Effect } from 'effect';
import type { Ai } from '#src/ai.ts';
import { AiError } from '#src/ai-error.ts';
import { combineAbortSignals } from '#src/internal/abort-signal.ts';
import { reasonFromSdkError } from '#src/internal/ai-error-from-sdk.ts';
import {
	type EffectifyCallbacks,
	makeRunPromise,
	wrapCallbacks,
} from '#src/internal/callbacks.ts';
import {
	CurrentCallSpan,
	composeCallbacks,
	decideCallbacks,
	modelIdOf,
	withCallSpan,
} from '#src/internal/tracing.ts';

// Unlike the other wrappers, `decide` has no deprecated `experimental_` callback aliases.
const CALLBACK_KEYS = ['onStart', 'onEnd'] as const;
type CallbackKeys = (typeof CALLBACK_KEYS)[number];

type DecisionQuestions = Parameters<
	typeof AiSdk.experimental_decide
>[0]['questions'];

type OriginalDecideDef<
	QUESTIONS extends DecisionQuestions,
	RUNTIME_CONTEXT extends Record<string, unknown>,
> = Parameters<typeof AiSdk.experimental_decide<QUESTIONS, RUNTIME_CONTEXT>>[0];

type DecideResult<
	QUESTIONS extends DecisionQuestions,
	RUNTIME_CONTEXT extends Record<string, unknown>,
> = Awaited<
	ReturnType<typeof AiSdk.experimental_decide<QUESTIONS, RUNTIME_CONTEXT>>
>;

type EffectDecideDef<
	QUESTIONS extends DecisionQuestions,
	RUNTIME_CONTEXT extends Record<string, unknown>,
	R,
> = EffectifyCallbacks<
	Omit<OriginalDecideDef<QUESTIONS, RUNTIME_CONTEXT>, '_internal'>,
	CallbackKeys,
	R
>;

export function experimental_decide<
	const QUESTIONS extends DecisionQuestions,
	RUNTIME_CONTEXT extends Record<string, unknown> = Record<string, unknown>,
	R = never,
>(
	params: EffectDecideDef<QUESTIONS, RUNTIME_CONTEXT, R>,
): Effect.Effect<DecideResult<QUESTIONS, RUNTIME_CONTEXT>, AiError, Ai | R> {
	return Effect.gen(function* () {
		const call = yield* CurrentCallSpan;
		const runPromise = yield* makeRunPromise<R>();
		const wrapped = wrapCallbacks(runPromise, params, CALLBACK_KEYS);

		return yield* Effect.tryPromise({
			try: (signal) =>
				AiSdk.experimental_decide({
					...params,
					...wrapped,
					...composeCallbacks(wrapped, decideCallbacks(call), {}),
					abortSignal: combineAbortSignals(signal, params.abortSignal),
				} as OriginalDecideDef<QUESTIONS, RUNTIME_CONTEXT>),
			catch: (cause) =>
				new AiError({
					method: 'decide',
					reason: reasonFromSdkError(cause),
				}),
		});
	}).pipe(
		withCallSpan(`decide ${modelIdOf(params.model)}`, {
			kind: 'client',
			attributes: { 'gen_ai.operation.name': 'decide' },
		}),
	);
}
