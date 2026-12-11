"""复用第 9 章的命令入口、数据和翻译评分。"""
from importlib import import_module

from lessons.ch09.chapter_cli import run as run_chapter
from lessons.ch09.recurrent_lab import ROOT
from lessons.ch09.translation_data import load_corpus

seq = import_module('lessons.ch09.07_seq2seq')


def run(section, experiment, name, *, uses_corpus=False):
    run_chapter(section, experiment, name, uses_corpus=uses_corpus, report_dir=ROOT/'reports/ch10')


def translation_runs(args, cases):
    corpus = load_corpus(args.download)
    updates = 8 if args.quick else seq.UPDATES
    rows = {}
    main = None
    for name, config, factory, lr in cases(corpus):
        model, history, elapsed = seq.train(corpus,config,updates=updates,lr=lr,model_factory=factory)
        row = dict(updates=updates, parameters=sum(p.numel() for p in model.parameters()),
                   learning_rate=lr, training_seconds=elapsed, history=history,
                   generated_validation=seq.evaluate_generation(model,corpus,1,128))
        if main is None:
            main = model
            row['teacher_test'] = seq.teacher_score(model,corpus.folds[2])
            row['generated_test'] = seq.evaluate_generation(model,corpus,2)
            row['examples'] = seq.examples(model,corpus.vocabs)
        rows[name] = row
    return corpus, main, rows


def translation_summary(rows):
    return {k: [r['history'][-1]['validation']['perplexity'],
                r['generated_validation']['mean_sentence_bleu2']]
            for k,r in rows.items()}
