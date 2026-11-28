import { runBot } from './vendor/makefun-bot.ts';
import { createStrategy, DEFAULT_CONFIG } from './strategy.ts';

await runBot(createStrategy(DEFAULT_CONFIG));
