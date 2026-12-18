const chapters = [
  {
    "name": "情感分析及数据集",
    "short": "影评数据",
    "question": "影评只读前半段，会不会把差评看成好评？",
    "intro": "上一章让模型从文本里学表示。现在给每条影评一个真实标签，让模型学着判断观众是否喜欢这部电影。读到“开头很棒”，你可能先判好评。如果后面接着“但后面两个小时令人失望”，结论就可能变了。",
    "caption": "三种编号有什么区别",
    "rows": [
      [
        "位置",
        "程序如何解释"
      ],
      [
        "0",
        "填充，读句子时跳过"
      ],
      [
        "1",
        "遇到一个词，词表里没有它"
      ],
      [
        "2 及以上",
        "训练词表里的具体词"
      ]
    ],
    "title": "把两条短评放进三列",
    "worked": "假设 great、film、but 分别编号 2、3、4。第一条 great film 变成 [2, 3, 0]。第二条 great film but boring 变成 [2, 3, 4]。第一条多了一个空位，第二条丢了关键的 boring。",
    "tip": "训练集统计词频，出现少于两次的词归入未知词。验证集直接使用同一张表。输入里的 0 是填充，标签里的 0 才是差评，1 是好评。两种数字各有自己的用途。",
    "principle": "IMDb 的每条评论长短不一，而一次训练要把许多条放进矩阵。先用训练集建词表，把词换成编号。短评在末尾补齐，长评只留前面若干词。电影评论的标签来自原文，截断却可能把决定这个标签的部分删掉。",
    "slug": "01_imdb",
    "options": [
      "length = 128",
      "length = 64"
    ],
    "readings": [
      {
        "section": "15.1",
        "device": "cpu",
        "option": {
          "length": 128
        },
        "seed": 1501,
        "torch": "2.4.1+cu121",
        "train": 3200,
        "valid": 800,
        "pos": 1600,
        "vocab": 18777,
        "total": 742155,
        "shape": [
          3200,
          128
        ],
        "unknown": 6856,
        "stats": [
          {
            "width": 32,
            "kept": 102325,
            "cut": 3190,
            "padding": 75
          },
          {
            "width": 64,
            "kept": 202554,
            "cut": 3040,
            "padding": 2246
          },
          {
            "width": 96,
            "kept": 296619,
            "cut": 2821,
            "padding": 10581
          },
          {
            "width": 128,
            "kept": 381677,
            "cut": 2366,
            "padding": 27923
          },
          {
            "width": 160,
            "kept": 447291,
            "cut": 1767,
            "padding": 64709
          },
          {
            "width": 192,
            "kept": 497286,
            "cut": 1378,
            "padding": 117114
          },
          {
            "width": 224,
            "kept": 536881,
            "cut": 1106,
            "padding": 179919
          },
          {
            "width": 256,
            "kept": 569103,
            "cut": 906,
            "padding": 250097
          }
        ],
        "selected": {
          "width": 128,
          "kept": 381677,
          "cut": 2366,
          "padding": 27923
        }
      },
      {
        "section": "15.1",
        "device": "cpu",
        "option": {
          "length": 64
        },
        "seed": 1501,
        "torch": "2.4.1+cu121",
        "train": 3200,
        "valid": 800,
        "pos": 1600,
        "vocab": 18777,
        "total": 742155,
        "shape": [
          3200,
          64
        ],
        "unknown": 3462,
        "stats": [
          {
            "width": 32,
            "kept": 102325,
            "cut": 3190,
            "padding": 75
          },
          {
            "width": 64,
            "kept": 202554,
            "cut": 3040,
            "padding": 2246
          },
          {
            "width": 96,
            "kept": 296619,
            "cut": 2821,
            "padding": 10581
          },
          {
            "width": 128,
            "kept": 381677,
            "cut": 2366,
            "padding": 27923
          },
          {
            "width": 160,
            "kept": 447291,
            "cut": 1767,
            "padding": 64709
          },
          {
            "width": 192,
            "kept": 497286,
            "cut": 1378,
            "padding": 117114
          },
          {
            "width": 224,
            "kept": 536881,
            "cut": 1106,
            "padding": 179919
          },
          {
            "width": 256,
            "kept": 569103,
            "cut": 906,
            "padding": 250097
          }
        ],
        "selected": {
          "width": 64,
          "kept": 202554,
          "cut": 3040,
          "padding": 2246
        }
      }
    ],
    "code": "x = torch.zeros(len(texts), width,\n                dtype=torch.long)\nfor i, text in enumerate(texts):\n    ids = [vocab.get(w, 1) for w in\n           text.split()[:width]]\n    x[i, :len(ids)] = torch.tensor(ids)",
    "explain": [
      "先建一张全零的整数表。enumerate 同时给出行号和文本。split 按空格分词，[:width] 只取开头，get 找不到词时返回 1。",
      "最后一行只写进实际保留的编号，剩余位置自然保持为 0。用 x.ne(0)就能找出有效位置，未知词也算有效。"
    ],
    "guide": "长度 128 时共保留 381677 个词，占原有 742155 个词的 51.43%。填充 27923 格，占 3200 × 128 格的 6.82%。两项分母不同，不能相加凑成 100%。",
    "change": "把长度上限从 128 改为 64",
    "contrast": "长度 64 时有 3040 条被截断，原词只保留约 27.29%。填充比例降到约 1.10%，省下了位置，也删掉了更多文字。",
    "exercise": "一行宽 6，实际读到 4 个词，其中 1 个是未知词。这一行有几个填充位置？",
    "expected": "先读终端里的矩阵形状，再看橙线与两根柱子。改参后比较保留的词数和需要截断的评论数。",
    "commands": [
      "$py = 'D:/Anaconda/envs/openmmlab/python.exe'\n& $py lessons/ch15/01_imdb.py --guided\n& $py lessons/ch15/01_imdb.py --length 64",
      "& $py exercises/ch15/01_imdb.py"
    ],
    "transition": "有了词的编号，模型怎样按顺序读完一句话？下一节借用第 14 章的词向量，观察双向 LSTM 的最后状态。"
  },
  {
    "name": "情感分析：使用循环神经网络",
    "short": "双向 LSTM",
    "question": "从左往右读完，再从右往左读，最后用哪两个向量？",
    "intro": "读 the story was slow but the ending was wonderful，前半句像批评，后半句有赞扬。上节已经得到一串编号。先查 GloVe 表，把每个编号换成 50 个数，再让 LSTM 边读边更新状态。它要把对整条评论有用的线索保留下来。",
    "caption": "跟着一条短评走一遍",
    "rows": [
      [
        "环节",
        "本例的形状"
      ],
      [
        "查表后",
        "最多 128 个位置，每个 50 维"
      ],
      [
        "最后隐藏状态",
        "每个方向 48 维"
      ],
      [
        "双向拼接和分类",
        "96 维 → 2 个原始分数"
      ]
    ],
    "title": "为什么不能直接拿最后一列",
    "worked": "如果有效词只有 9 个，剩下的 119 个都是填充。直接在 128 步上递推，后续状态仍可能受到偏置和记忆更新的影响。即使填充向量全是 0，网络也不一定保持原状。",
    "tip": "程序告诉框架每条评论的真实长度。单层双向 LSTM 返回的 h 中，第 0 行是正向读完的状态，第 1 行是反向读完的状态。这样各方向都读到了自己的终点。",
    "principle": "正向网络从开头读到末尾，反向网络从末尾读到开头。各自读完整段后都有一份摘要。拼起这两份摘要，用一个线性层产生差评、好评两个分数。训练用交叉熵，展示时再把两个得分转成概率。",
    "slug": "02_bilstm",
    "options": [
      "bidirectional = 1",
      "bidirectional = 0"
    ],
    "readings": [
      {
        "section": "15.2",
        "device": "cuda",
        "option": {
          "bidirectional": 1
        },
        "seed": 1502,
        "torch": "2.4.1+cu121",
        "history": [
          {
            "loss": 0.7068107724189758,
            "correct": 400,
            "count": 800,
            "confusion": [
              [
                400,
                0
              ],
              [
                400,
                0
              ]
            ]
          },
          {
            "loss": 0.6427710056304932,
            "correct": 500,
            "count": 800,
            "confusion": [
              [
                137,
                263
              ],
              [
                37,
                363
              ]
            ]
          },
          {
            "loss": 0.6040334105491638,
            "correct": 541,
            "count": 800,
            "confusion": [
              [
                213,
                187
              ],
              [
                72,
                328
              ]
            ]
          },
          {
            "loss": 0.5242722034454346,
            "correct": 596,
            "count": 800,
            "confusion": [
              [
                293,
                107
              ],
              [
                97,
                303
              ]
            ]
          },
          {
            "loss": 0.5630125999450684,
            "correct": 573,
            "count": 800,
            "confusion": [
              [
                337,
                63
              ],
              [
                164,
                236
              ]
            ]
          },
          {
            "loss": 0.5341545939445496,
            "correct": 591,
            "count": 800,
            "confusion": [
              [
                347,
                53
              ],
              [
                156,
                244
              ]
            ]
          },
          {
            "loss": 0.5133896470069885,
            "correct": 606,
            "count": 800,
            "confusion": [
              [
                316,
                84
              ],
              [
                110,
                290
              ]
            ]
          }
        ],
        "reviews": [
          "this movie was great",
          "this movie was terrible",
          "the story was slow but the ending was wonderful"
        ],
        "prob": [
          0.673244059085846,
          0.057051435112953186,
          0.5545827746391296
        ],
        "vocab": 18777,
        "matched": 17799,
        "dim": 96,
        "trainable": 38594
      },
      {
        "section": "15.2",
        "device": "cuda",
        "option": {
          "bidirectional": 0
        },
        "seed": 1502,
        "torch": "2.4.1+cu121",
        "history": [
          {
            "loss": 0.6947896480560303,
            "correct": 391,
            "count": 800,
            "confusion": [
              [
                165,
                235
              ],
              [
                174,
                226
              ]
            ]
          },
          {
            "loss": 0.6858758330345154,
            "correct": 477,
            "count": 800,
            "confusion": [
              [
                85,
                315
              ],
              [
                8,
                392
              ]
            ]
          },
          {
            "loss": 0.6647504568099976,
            "correct": 495,
            "count": 800,
            "confusion": [
              [
                252,
                148
              ],
              [
                157,
                243
              ]
            ]
          },
          {
            "loss": 0.5844491720199585,
            "correct": 566,
            "count": 800,
            "confusion": [
              [
                265,
                135
              ],
              [
                99,
                301
              ]
            ]
          },
          {
            "loss": 0.6518303751945496,
            "correct": 503,
            "count": 800,
            "confusion": [
              [
                368,
                32
              ],
              [
                265,
                135
              ]
            ]
          },
          {
            "loss": 0.5888838768005371,
            "correct": 569,
            "count": 800,
            "confusion": [
              [
                240,
                160
              ],
              [
                71,
                329
              ]
            ]
          },
          {
            "loss": 0.5590832233428955,
            "correct": 583,
            "count": 800,
            "confusion": [
              [
                295,
                105
              ],
              [
                112,
                288
              ]
            ]
          }
        ],
        "reviews": [
          "this movie was great",
          "this movie was terrible",
          "the story was slow but the ending was wonderful"
        ],
        "prob": [
          0.6416904926300049,
          0.1608893871307373,
          0.6307857036590576
        ],
        "vocab": 18777,
        "matched": 17799,
        "dim": 48,
        "trainable": 19298
      }
    ],
    "code": "lengths = ids.ne(0).sum(1).cpu()\npacked = pack_padded_sequence(\n    self.embed(ids), lengths,\n    batch_first=True, enforce_sorted=False)\n_, (h, _) = self.lstm(packed)\nsummary = h.transpose(0, 1).flatten(1)",
    "explain": [
      "ne(0) 找到非填充词，sum(1) 逐行计数。pack_padded_sequence 让循环只处理这些词。这里允许各行不按长度排序。",
      "h 的三个轴按方向、样本、特征排列。transpose 先把样本放到最前，flatten(1) 再把两个方向各 48 个数接成 96 个。"
    ],
    "guide": "双向模型最终答对 606/800 条。this movie was great 的好评概率为 67.3%，把 great 改成 terrible 后是 5.7%。转折句约 55.5%，模型的判断接近分界线。",
    "change": "去掉反向网络，保留同样的影评",
    "contrast": "单向模型拼接前只有一份 48 维摘要，验证答对 583/800 条。转折句约 63.1%。参数量也变少了，一次比较无法单独证明方向数的影响。",
    "exercise": "单层双向 LSTM 每个方向的隐藏宽度是 32。拼接两份最终状态后，一条评论有多少个数？",
    "expected": "两次各训练六轮，冻结相同的词向量。先记录验证答对数，再比较第三条转折短评的好评概率。",
    "commands": [
      "$py = 'D:/Anaconda/envs/openmmlab/python.exe'\n& $py lessons/ch15/02_bilstm.py --guided\n& $py lessons/ch15/02_bilstm.py --bidirectional 0",
      "& $py exercises/ch15/02_bilstm.py"
    ],
    "transition": "LSTM 逐步读完一句话。如果只需要寻找一小段有用的表达，能否让许多窗口同时去找？"
  },
  {
    "name": "情感分析：使用卷积神经网络",
    "short": "文本卷积",
    "question": "一段短语出现在句首还是句尾，卷积怎样把它找出来？",
    "intro": "继续读上节那条先批评、后赞扬的短评。要找 story was slow 这样的局部表达，可以用同一组参数先读前三个词，再向右移动一个词。每个位置得到一个响应，表示这一段与当前卷积核学到的模式有多匹配。",
    "caption": "9 个词，步幅 1，无额外填充",
    "rows": [
      [
        "窗口宽度",
        "有效起点个数"
      ],
      [
        "3 个词",
        "9 − 3 + 1 = 7"
      ],
      [
        "4 个词",
        "9 − 4 + 1 = 6"
      ],
      [
        "5 个词",
        "9 − 5 + 1 = 5"
      ]
    ],
    "title": "先手算一次最大时间汇聚",
    "worked": "一个通道在三个位置得到 −1、0.8、0.3，经过 ReLU 后是 0、0.8、0.3，再取最大值，留下 0.8。另一个通道独立取自己的峰值。本例每种宽度有 32 个通道，最后合成 96 个数。",
    "tip": "每个词同时查两张 50 维的表。一张固定，保留原来的词义信息，另一张随影评任务调整。拼成 100 维以后，卷积只沿词序列滑动。跨过真实句尾的窗口会被屏蔽。",
    "principle": "textCNN 用多种宽度寻找不同长度的模式。每个通道沿整句话取最大值，再把各通道的峰值拼起来分类。它能保留某种模式曾经出现的信号，单独看这个最大值却不知道它出现在哪里、出现过几次。",
    "slug": "03_textcnn",
    "options": [
      "wide = 1",
      "wide = 0"
    ],
    "readings": [
      {
        "section": "15.3",
        "device": "cuda",
        "option": {
          "wide": 1
        },
        "seed": 1503,
        "torch": "2.4.1+cu121",
        "widths": [
          3,
          4,
          5
        ],
        "channel": 6,
        "windows": [
          "the story was",
          "story was slow",
          "was slow but",
          "slow but the",
          "but the ending",
          "the ending was",
          "ending was wonderful"
        ],
        "response": [
          0.0,
          0.4148519039154053,
          0.0,
          0.07734319567680359,
          0.0,
          0.8401111364364624,
          0.0
        ],
        "top": 5,
        "reviews": [
          "this movie was great",
          "this movie was terrible",
          "the story was slow but the ending was wonderful"
        ],
        "prob": [
          0.5491408109664917,
          0.23242655396461487,
          0.561781108379364
        ],
        "history": [
          {
            "loss": 0.7043944597244263,
            "correct": 390,
            "count": 800,
            "confusion": [
              [
                381,
                19
              ],
              [
                391,
                9
              ]
            ]
          },
          {
            "loss": 0.5664604306221008,
            "correct": 594,
            "count": 800,
            "confusion": [
              [
                240,
                160
              ],
              [
                46,
                354
              ]
            ]
          },
          {
            "loss": 0.4944470226764679,
            "correct": 613,
            "count": 800,
            "confusion": [
              [
                307,
                93
              ],
              [
                94,
                306
              ]
            ]
          },
          {
            "loss": 0.4705411195755005,
            "correct": 625,
            "count": 800,
            "confusion": [
              [
                281,
                119
              ],
              [
                56,
                344
              ]
            ]
          },
          {
            "loss": 0.4976498782634735,
            "correct": 614,
            "count": 800,
            "confusion": [
              [
                344,
                56
              ],
              [
                130,
                270
              ]
            ]
          },
          {
            "loss": 0.4906836748123169,
            "correct": 627,
            "count": 800,
            "confusion": [
              [
                341,
                59
              ],
              [
                114,
                286
              ]
            ]
          },
          {
            "loss": 0.4953625500202179,
            "correct": 630,
            "count": 800,
            "confusion": [
              [
                322,
                78
              ],
              [
                92,
                308
              ]
            ]
          }
        ],
        "vocab": 18777,
        "matched": 17799,
        "trainable": 977540
      },
      {
        "section": "15.3",
        "device": "cuda",
        "option": {
          "wide": 0
        },
        "seed": 1503,
        "torch": "2.4.1+cu121",
        "widths": [
          1
        ],
        "channel": 66,
        "windows": [
          "the",
          "story",
          "was",
          "slow",
          "but",
          "the",
          "ending",
          "was",
          "wonderful"
        ],
        "response": [
          0.0,
          0.0,
          0.0,
          0.04812460020184517,
          0.0,
          0.0,
          0.0,
          0.0,
          2.1359903812408447
        ],
        "top": 8,
        "reviews": [
          "this movie was great",
          "this movie was terrible",
          "the story was slow but the ending was wonderful"
        ],
        "prob": [
          0.8566716313362122,
          0.07737331092357635,
          0.8989730477333069
        ],
        "history": [
          {
            "loss": 0.7324787378311157,
            "correct": 400,
            "count": 800,
            "confusion": [
              [
                400,
                0
              ],
              [
                400,
                0
              ]
            ]
          },
          {
            "loss": 0.5878524780273438,
            "correct": 583,
            "count": 800,
            "confusion": [
              [
                331,
                69
              ],
              [
                148,
                252
              ]
            ]
          },
          {
            "loss": 0.5098800659179688,
            "correct": 606,
            "count": 800,
            "confusion": [
              [
                272,
                128
              ],
              [
                66,
                334
              ]
            ]
          },
          {
            "loss": 0.4815196692943573,
            "correct": 619,
            "count": 800,
            "confusion": [
              [
                302,
                98
              ],
              [
                83,
                317
              ]
            ]
          },
          {
            "loss": 0.4947606921195984,
            "correct": 619,
            "count": 800,
            "confusion": [
              [
                335,
                65
              ],
              [
                116,
                284
              ]
            ]
          },
          {
            "loss": 0.4988042116165161,
            "correct": 630,
            "count": 800,
            "confusion": [
              [
                337,
                63
              ],
              [
                107,
                293
              ]
            ]
          },
          {
            "loss": 0.5068292021751404,
            "correct": 630,
            "count": 800,
            "confusion": [
              [
                314,
                86
              ],
              [
                84,
                316
              ]
            ]
          }
        ],
        "vocab": 18777,
        "matched": 17799,
        "trainable": 948740
      }
    ],
    "code": "x = torch.cat([self.fixed(ids),\n               self.tuned(ids)], -1)\nx = x.transpose(1, 2)\ny = conv(x).relu()\npeaks = [r.amax(dim=2)\n         for r in self.responses(ids)]",
    "explain": [
      "把两处关键行放在一起读。cat 沿最后一维拼接。transpose 换成一维卷积需要的 [批量, 通道, 词数]，conv 在词数方向滑动。",
      "responses 先把碰到填充的无效窗口清零。ReLU 后的响应都非负，amax(dim=2) 会在每个通道里保留最大的一个值。"
    ],
    "guide": "从第 6 个词开始，窗口覆盖 the ending was，响应约 0.84。它只贡献 96 个数中的一个。要判断好评还是差评，还要看其他通道以及分类层怎样使用这些数。",
    "change": "让所有通道一次只看一个词",
    "contrast": "宽度为 1 时峰值落在 wonderful。两组都答对 630/800 条，但这句的好评概率从 56.2% 变成 89.9%。相同的准确率可以来自不同的预测。",
    "exercise": "一条评论有 8 个有效词，卷积窗口宽 3、步幅 1，只允许完整窗口。能得到几个有效起点？",
    "expected": "先手动数到第六个词，核对原图。再运行第三行，观察最强窗口和验证准确率是否一起改变。",
    "commands": [
      "$py = 'D:/Anaconda/envs/openmmlab/python.exe'\n& $py lessons/ch15/03_textcnn.py --guided\n& $py lessons/ch15/03_textcnn.py --wide 0",
      "& $py exercises/ch15/03_textcnn.py"
    ],
    "transition": "前三节都给整条影评一个标签。下一节换成两句话，判断第二句能不能从第一句推出来。"
  },
  {
    "name": "自然语言推断与数据集",
    "short": "句对关系",
    "question": "知道一个孩子正在跑，能推出他在去学校吗？",
    "intro": "情感分类只需要一段话。自然语言推断给出两段文字。第一句叫前提，我们暂且接受它为真。第二句叫假设，任务是判断前提与假设之间的关系。读题时只使用前提给的信息。",
    "caption": "把三类标签变成判断问题",
    "rows": [
      [
        "项目编号",
        "如何判断"
      ],
      [
        "0　蕴含",
        "前提为真时，假设一定成立"
      ],
      [
        "1　矛盾",
        "前提为真时，假设不可能成立"
      ],
      [
        "2　中立",
        "既可能成立，也可能不成立"
      ]
    ],
    "title": "交换顺序再问一次",
    "worked": "从“穿红外套的孩子在跑”到“孩子在跑”，只是删去了一项信息。倒过来，从“孩子在跑”推断“穿红外套”，就需要额外证据。孩子也可能穿着蓝外套。把原句倒过来，蕴含就变成了中立。",
    "tip": "SNLI 是带人工关系标签的英语句对数据。不同发布版本的数字编号可能不同。准备程序先读取原始类别名，再转为上表顺序。未达成标签共识的样本不参加训练。",
    "principle": "假定说的是同一时刻、同一个孩子。前提是“一个穿红外套的孩子正在跑”。这足以推出孩子在跑，也排除了他静止站立。但去学校和去公园都说得通，所以“孩子正跑去学校”只能判为中立。",
    "slug": "04_snli",
    "options": [
      "reverse = 0",
      "reverse = 1"
    ],
    "readings": [
      {
        "section": "15.4",
        "device": "cpu",
        "option": {
          "reverse": 0
        },
        "seed": 1504,
        "torch": "2.4.1+cu121",
        "train_counts": [
          3200,
          3200,
          3200
        ],
        "valid_counts": [
          300,
          300,
          300
        ],
        "vocab": 3909,
        "shape": [
          9600,
          32
        ],
        "truncated": [
          99,
          0
        ],
        "examples": [
          {
            "p": "a child in a red coat is running",
            "h": "a child is running",
            "label": 0,
            "why": "删去衣服细节，动作仍然成立。"
          },
          {
            "p": "a child in a red coat is running",
            "h": "the child is standing still",
            "label": 1,
            "why": "同一时刻，正在跑与静止站立冲突。"
          },
          {
            "p": "a child in a red coat is running",
            "h": "the child is running to school",
            "label": 2,
            "why": "前提没有给出去向，去学校有可能。"
          }
        ],
        "labels": [
          "蕴含",
          "矛盾",
          "中立"
        ]
      },
      {
        "section": "15.4",
        "device": "cpu",
        "option": {
          "reverse": 1
        },
        "seed": 1504,
        "torch": "2.4.1+cu121",
        "train_counts": [
          3200,
          3200,
          3200
        ],
        "valid_counts": [
          300,
          300,
          300
        ],
        "vocab": 3909,
        "shape": [
          9600,
          32
        ],
        "truncated": [
          99,
          0
        ],
        "examples": [
          {
            "p": "a child is running",
            "h": "a child in a red coat is running",
            "label": 2,
            "why": "仅知道在跑，无法推出外套颜色。"
          },
          {
            "p": "the child is standing still",
            "h": "a child in a red coat is running",
            "label": 1,
            "why": "静止站立与正在跑不能同时成立。"
          },
          {
            "p": "the child is running to school",
            "h": "a child in a red coat is running",
            "label": 2,
            "why": "知道去学校，也推不出穿了红外套。"
          }
        ],
        "labels": [
          "蕴含",
          "矛盾",
          "中立"
        ]
      }
    ],
    "code": "p, h, y = zip(*train)\na = encode(p, vocab, 32)\nb = encode(h, vocab, 32)\ncounts = [Counter(y)[k]\n          for k in range(3)]",
    "explain": [
      "每条记录有前提、假设和标签三项。zip(*train) 把多条记录按列取出，三列相同下标仍对应同一道题。",
      "两句话共用一张训练词表，各保留前 32 个词。两张编号表都是 [9600, 32]。Counter 用来核对三类分别有多少条。这里还没有训练分类器。"
    ],
    "guide": "从上到下依次是蕴含、矛盾、中立。第三句增加了 to school。没有给出去向时，无法断定它一定为假。只凭词语重合度，容易把它误判成蕴含。",
    "change": "把三道题的前提和假设交换",
    "contrast": "交换后依次是中立、矛盾、中立。第一题需要补出外套颜色，已知信息不够。第二题同一时刻的动作依旧冲突。",
    "exercise": "前提是“小王在读书”，假设是“小王在读小说”。按照本节编号，填 0、1 或 2。",
    "expected": "先遮住图右边的标签，用自己的话解释第三题。再交换顺序，找出标签发生变化的那一题。",
    "commands": [
      "$py = 'D:/Anaconda/envs/openmmlab/python.exe'\n& $py lessons/ch15/04_snli.py --guided\n& $py lessons/ch15/04_snli.py --reverse 1",
      "& $py exercises/ch15/04_snli.py"
    ],
    "transition": "判断关系需要比较两句中相同和新增的部分。下一节让模型为每个词找对应内容。"
  },
  {
    "name": "自然语言推断：使用注意力",
    "short": "词语对齐",
    "question": "假设里多了 school，前提中有哪个词能支持它？",
    "intro": "沿用上一节的第三题。两句都在说 child 和 running，第二句还说了 to school。如果只把两句各压成一个向量，再去比较，细节很容易丢失。可分解注意力模型先让两边逐词寻找对应内容。",
    "caption": "对齐、比较、汇总",
    "rows": [
      [
        "步骤",
        "得到什么"
      ],
      [
        "对齐",
        "给每个词一份来自另一句的信息"
      ],
      [
        "比较",
        "逐词提取相同和不同的线索"
      ],
      [
        "汇总",
        "把两边的证据合成三个类别得分"
      ]
    ],
    "title": "读懂热图里的一行",
    "worked": "假设只有两个候选，向量分别为 [1, 0] 和 [0, 2]。若权重为 0.75、0.25，加权结果就是 [0.75, 0.5]。较大的权重表示读入了更多对应位置的信息，不能据此断言某个词证明了假设。",
    "tip": "即使找不到对应词，softmax 仍会把一整行权重分完。本例中 school 也会分到一行总和为 1 的权重。这正是要再做比较和分类的原因。",
    "principle": "先算每一对词的匹配分数。对假设中的某一个词，把它对应的那一行分数变成权重，再用这些权重对前提词向量加权平均。将原词和得到的向量拼在一起做比较。交换方向再做一次，汇总两边的比较结果后分类。",
    "slug": "05_attention",
    "options": [
      "uniform = 0",
      "uniform = 1"
    ],
    "readings": [
      {
        "section": "15.5",
        "device": "cuda",
        "option": {
          "uniform": 0
        },
        "seed": 1505,
        "torch": "2.4.1+cu121",
        "history": [
          {
            "loss": 1.1018269062042236,
            "correct": 291,
            "count": 900,
            "confusion": [
              [
                17,
                212,
                71
              ],
              [
                31,
                206,
                63
              ],
              [
                48,
                184,
                68
              ]
            ]
          },
          {
            "loss": 1.0216867923736572,
            "correct": 458,
            "count": 900,
            "confusion": [
              [
                220,
                23,
                57
              ],
              [
                155,
                61,
                84
              ],
              [
                102,
                21,
                177
              ]
            ]
          },
          {
            "loss": 0.9976314902305603,
            "correct": 463,
            "count": 900,
            "confusion": [
              [
                240,
                8,
                52
              ],
              [
                178,
                53,
                69
              ],
              [
                112,
                18,
                170
              ]
            ]
          },
          {
            "loss": 0.966086745262146,
            "correct": 494,
            "count": 900,
            "confusion": [
              [
                204,
                43,
                53
              ],
              [
                107,
                123,
                70
              ],
              [
                79,
                54,
                167
              ]
            ]
          },
          {
            "loss": 0.9478813409805298,
            "correct": 498,
            "count": 900,
            "confusion": [
              [
                210,
                43,
                47
              ],
              [
                116,
                131,
                53
              ],
              [
                85,
                58,
                157
              ]
            ]
          },
          {
            "loss": 0.9365403056144714,
            "correct": 496,
            "count": 900,
            "confusion": [
              [
                184,
                24,
                92
              ],
              [
                91,
                104,
                105
              ],
              [
                61,
                31,
                208
              ]
            ]
          },
          {
            "loss": 0.9227566123008728,
            "correct": 512,
            "count": 900,
            "confusion": [
              [
                184,
                60,
                56
              ],
              [
                78,
                158,
                64
              ],
              [
                68,
                62,
                170
              ]
            ]
          },
          {
            "loss": 0.9055461883544922,
            "correct": 512,
            "count": 900,
            "confusion": [
              [
                214,
                37,
                49
              ],
              [
                98,
                132,
                70
              ],
              [
                83,
                51,
                166
              ]
            ]
          }
        ],
        "valid": {
          "loss": 0.9055461883544922,
          "correct": 512,
          "count": 900,
          "confusion": [
            [
              214,
              37,
              49
            ],
            [
              98,
              132,
              70
            ],
            [
              83,
              51,
              166
            ]
          ]
        },
        "examples": [
          [
            "a child in a red coat is running",
            "a child is running"
          ],
          [
            "a child in a red coat is running",
            "the child is standing still"
          ],
          [
            "a child in a red coat is running",
            "the child is running to school"
          ]
        ],
        "probs": [
          [
            0.5330588817596436,
            0.27607181668281555,
            0.1908692866563797
          ],
          [
            0.39413419365882874,
            0.2972407639026642,
            0.3086250126361847
          ],
          [
            0.16088427603244781,
            0.24720074236392975,
            0.5919150114059448
          ]
        ],
        "labels": [
          "蕴含",
          "矛盾",
          "中立"
        ],
        "left": [
          "a",
          "child",
          "in",
          "a",
          "red",
          "coat",
          "is",
          "running"
        ],
        "right": [
          "the",
          "child",
          "is",
          "running",
          "to",
          "school"
        ],
        "attention": [
          [
            0.12702690064907074,
            0.12328317016363144,
            0.13125711679458618,
            0.12702690064907074,
            0.11204904317855835,
            0.11344552785158157,
            0.10022469609975815,
            0.16568665206432343
          ],
          [
            0.1255902349948883,
            0.15329062938690186,
            0.12689580023288727,
            0.1255902349948883,
            0.09786573797464371,
            0.1057465448975563,
            0.09115990251302719,
            0.17386096715927124
          ],
          [
            0.12539003789424896,
            0.12736095488071442,
            0.12608733773231506,
            0.12539003789424896,
            0.1202986016869545,
            0.12273839116096497,
            0.12068979442119598,
            0.13204479217529297
          ],
          [
            0.0806463211774826,
            0.06450436264276505,
            0.08366255462169647,
            0.0806463211774826,
            0.045543212443590164,
            0.06288158148527145,
            0.03506516292691231,
            0.547050416469574
          ],
          [
            0.09094929695129395,
            0.07508976012468338,
            0.10361866652965546,
            0.09094929695129395,
            0.047811076045036316,
            0.05988042429089546,
            0.03307567164301872,
            0.49862584471702576
          ],
          [
            0.10047025233507156,
            0.08733346313238144,
            0.11720653623342514,
            0.10047025233507156,
            0.05282246321439743,
            0.05790156498551369,
            0.04032336547970772,
            0.4434720277786255
          ]
        ],
        "vocab": 3909,
        "matched": 3837
      },
      {
        "section": "15.5",
        "device": "cuda",
        "option": {
          "uniform": 1
        },
        "seed": 1505,
        "torch": "2.4.1+cu121",
        "history": [
          {
            "loss": 1.1018269062042236,
            "correct": 291,
            "count": 900,
            "confusion": [
              [
                17,
                212,
                71
              ],
              [
                31,
                206,
                63
              ],
              [
                48,
                184,
                68
              ]
            ]
          },
          {
            "loss": 1.0216867923736572,
            "correct": 458,
            "count": 900,
            "confusion": [
              [
                220,
                23,
                57
              ],
              [
                155,
                61,
                84
              ],
              [
                102,
                21,
                177
              ]
            ]
          },
          {
            "loss": 0.9976314902305603,
            "correct": 463,
            "count": 900,
            "confusion": [
              [
                240,
                8,
                52
              ],
              [
                178,
                53,
                69
              ],
              [
                112,
                18,
                170
              ]
            ]
          },
          {
            "loss": 0.966086745262146,
            "correct": 494,
            "count": 900,
            "confusion": [
              [
                204,
                43,
                53
              ],
              [
                107,
                123,
                70
              ],
              [
                79,
                54,
                167
              ]
            ]
          },
          {
            "loss": 0.9478813409805298,
            "correct": 498,
            "count": 900,
            "confusion": [
              [
                210,
                43,
                47
              ],
              [
                116,
                131,
                53
              ],
              [
                85,
                58,
                157
              ]
            ]
          },
          {
            "loss": 0.9365403056144714,
            "correct": 496,
            "count": 900,
            "confusion": [
              [
                184,
                24,
                92
              ],
              [
                91,
                104,
                105
              ],
              [
                61,
                31,
                208
              ]
            ]
          },
          {
            "loss": 0.9227566123008728,
            "correct": 512,
            "count": 900,
            "confusion": [
              [
                184,
                60,
                56
              ],
              [
                78,
                158,
                64
              ],
              [
                68,
                62,
                170
              ]
            ]
          },
          {
            "loss": 0.9055461883544922,
            "correct": 512,
            "count": 900,
            "confusion": [
              [
                214,
                37,
                49
              ],
              [
                98,
                132,
                70
              ],
              [
                83,
                51,
                166
              ]
            ]
          }
        ],
        "valid": {
          "loss": 0.9332101941108704,
          "correct": 510,
          "count": 900,
          "confusion": [
            [
              222,
              32,
              46
            ],
            [
              109,
              123,
              68
            ],
            [
              95,
              40,
              165
            ]
          ]
        },
        "examples": [
          [
            "a child in a red coat is running",
            "a child is running"
          ],
          [
            "a child in a red coat is running",
            "the child is standing still"
          ],
          [
            "a child in a red coat is running",
            "the child is running to school"
          ]
        ],
        "probs": [
          [
            0.530975341796875,
            0.267100989818573,
            0.201923668384552
          ],
          [
            0.383406400680542,
            0.29086944460868835,
            0.32572412490844727
          ],
          [
            0.17377394437789917,
            0.26314908266067505,
            0.5630769729614258
          ]
        ],
        "labels": [
          "蕴含",
          "矛盾",
          "中立"
        ],
        "left": [
          "a",
          "child",
          "in",
          "a",
          "red",
          "coat",
          "is",
          "running"
        ],
        "right": [
          "the",
          "child",
          "is",
          "running",
          "to",
          "school"
        ],
        "attention": [
          [
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125
          ],
          [
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125
          ],
          [
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125
          ],
          [
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125
          ],
          [
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125
          ],
          [
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125,
            0.125
          ]
        ],
        "vocab": 3909,
        "matched": 3837
      }
    ],
    "code": "scores = (self.attend(a) @\n          self.attend(b).transpose(1, 2))\nab = align(scores, vb)\nba = align(scores.transpose(1, 2), va)\nmatched_b = ba @ a",
    "explain": [
      "a 是前提，b 是假设。这里的 @ 在每条样本内做矩阵乘法。把两个词序列的轴交换，就能从另一边发起查询。",
      "align 把填充列分数设为负无穷，再沿最后一维做 softmax。两次归一化的分母不同。热图用 ba，最后一行计算假设每个词读到的前提信息。"
    ],
    "guide": "running 分给前提 running 的权重约 0.547。school 也把约 0.443 分给 running，仍然没有给出目的地的证据。第三题的中立概率约 59.2%。",
    "change": "评估时把注意力换成均匀权重",
    "contrast": "8 个前提词各占 0.125。中立概率变为约 56.3%。900 对验证题从答对 512 对变为 510 对。这次差距很小，单次实验不足以证明稳定优势。",
    "exercise": "假设有 4 个词，前提有 6 个有效词。假设的每个词都看向前提全部词，未填充的对齐表共有几个格子？",
    "expected": "先观察颜色最深的格子，再运行第三行。两次训练条件一致，改动只发生在评估时，程序会从同一种子重新训练。",
    "commands": [
      "$py = 'D:/Anaconda/envs/openmmlab/python.exe'\n& $py lessons/ch15/05_attention.py --guided\n& $py lessons/ch15/05_attention.py --uniform 1",
      "& $py exercises/ch15/05_attention.py"
    ],
    "transition": "本节专门为句对设计了网络。下一节复用预训练 BERT，先弄清应该从哪些位置读取答案。"
  },
  {
    "name": "针对序列级和词元级应用微调BERT",
    "short": "BERT 输出",
    "question": "同一个 BERT，怎样既能评影评，又能圈出答案？",
    "intro": "第 14 章里，BERT 让一句话中每个位置都有上下文向量。现在把这些向量交给任务需要的最后几层，也就是输出头。决定读哪些位置之前，先想清楚一道题需要交几个答案。",
    "caption": "输出由任务决定",
    "rows": [
      [
        "任务",
        "读哪些向量，输出什么"
      ],
      [
        "单文本分类",
        "句首 → 每个类别一个分数"
      ],
      [
        "句对分类或回归",
        "句首 → 类别分数或一个数"
      ],
      [
        "词元标注",
        "每个有效词 → 一组标签分数"
      ],
      [
        "抽取式问答",
        "原文每个位置 → 起点与终点分数"
      ]
    ],
    "title": "把红外套的句子改成问答",
    "worked": "问 what is the child wearing，原文为 a child in a red coat is running。只给原文编号，从 0 开始，red 在 4，coat 在 5。正确答案是闭区间 4 到 5。问题里的词、特殊标记和填充都不能当作原文答案。",
    "tip": "起点分数在所有原文位置上归一化，终点也单独归一化。比较每种起止组合的概率乘积，只允许终点大于或等于起点。这样即使两个最高分位置顺序颠倒，也能选出合法片段。",
    "principle": "判好评或差评，每条影评只要一个结论。判断句对关系，也只要一个结论。两者都可以读开头的汇总标记。若要标注人名，就得逐词读。如果问题要求从原文抽出一个片段，还要分别预测片段在哪里开始、在哪里结束。",
    "slug": "06_heads",
    "options": [
      "steps = 30",
      "steps = 0"
    ],
    "readings": [
      {
        "section": "15.6",
        "device": "cuda",
        "option": {
          "steps": 30
        },
        "seed": 1506,
        "torch": "2.4.1+cu121",
        "question": "what is the child wearing",
        "passage": [
          "a",
          "child",
          "in",
          "a",
          "red",
          "coat",
          "is",
          "running"
        ],
        "prob": [
          [
            1.8019959135973096e-10,
            6.356269466323283e-08,
            9.647183496497291e-09,
            5.208465658768091e-09,
            0.9999984502792358,
            1.4096723361944896e-06,
            3.939197412705653e-09,
            2.7091825671732295e-08
          ],
          [
            1.7383523787106725e-10,
            8.6295074197551e-07,
            6.797521336920909e-07,
            2.122219733280417e-08,
            2.0853676687693223e-05,
            0.9999680519104004,
            4.004462880402571e-06,
            5.566304480453255e-06
          ]
        ],
        "target": [
          4,
          5
        ],
        "offsets": [
          4,
          5
        ],
        "answer": "red coat",
        "loss": [
          1.9248502254486084,
          0.6277097463607788,
          0.1946931928396225,
          0.06726556271314621,
          0.026265647262334824,
          0.011525100097060204,
          0.005599258467555046,
          0.0029655881226062775,
          0.0016896834131330252,
          0.0010243371361866593,
          0.0006550333346240222,
          0.00043863849714398384,
          0.0003058672009501606,
          0.00022102992807049304,
          0.0001647824828978628,
          0.00012628789409063756,
          9.91732522379607e-05,
          7.974527397891507e-05,
          6.538243178511038e-05,
          5.459515887196176e-05,
          4.631086630979553e-05,
          3.987406307714991e-05,
          3.4808010241249576e-05,
          3.075513450312428e-05,
          2.7477051844471134e-05,
          2.4794970158836804e-05,
          2.253009006381035e-05,
          2.074202348012477e-05,
          1.919236092362553e-05,
          1.788110239431262e-05,
          1.674865052336827e-05
        ],
        "first": 7,
        "shapes": [
          [
            1,
            2
          ],
          [
            1,
            3
          ],
          [
            1,
            4,
            4
          ],
          [
            2,
            8
          ]
        ]
      },
      {
        "section": "15.6",
        "device": "cuda",
        "option": {
          "steps": 0
        },
        "seed": 1506,
        "torch": "2.4.1+cu121",
        "question": "what is the child wearing",
        "passage": [
          "a",
          "child",
          "in",
          "a",
          "red",
          "coat",
          "is",
          "running"
        ],
        "prob": [
          [
            0.1553225815296173,
            0.04238581284880638,
            0.0643472746014595,
            0.22817757725715637,
            0.16622748970985413,
            0.10579323768615723,
            0.15472307801246643,
            0.08302301168441772
          ],
          [
            0.22181876003742218,
            0.08954116702079773,
            0.08998124301433563,
            0.15415547788143158,
            0.0634126365184784,
            0.12805412709712982,
            0.12040825188159943,
            0.13262832164764404
          ]
        ],
        "target": [
          4,
          5
        ],
        "offsets": [
          3,
          3
        ],
        "answer": "a",
        "loss": [
          1.9248502254486084
        ],
        "first": 7,
        "shapes": [
          [
            1,
            2
          ],
          [
            1,
            3
          ],
          [
            1,
            4,
            4
          ],
          [
            2,
            8
          ]
        ]
      }
    ],
    "code": "first = len(question.split()) + 2\nhidden = z[2, first:len(words)-1]\nscores = head(hidden).T\nloss = F.cross_entropy(scores, target)",
    "explain": [
      "批内下标 2 是第三条输入。句首和问题后的分隔标记各占一位，所以加 2。切片在最后的分隔标记之前停止，留下八个原文位置。",
      "线性层把每个 256 维向量变成两个分数。转置后形状为 [2, 8]，两行分别预测起点和终点，正确位置是 4 和 5。其他头只演示形状。"
    ],
    "guide": "训练 30 步，绿色起点落在 red，蓝色终点落在 coat。这里训练和展示用的是同一道题，只验证位置选择和学习过程。新问题的表现需要另做评估。",
    "change": "回到问答头还没训练的时候",
    "contrast": "随机问答头选到了下标 3 到 3 的 a。加载预训练参数后，新加的输出层仍需要任务标签指导。",
    "exercise": "原文有 12 个词，每个词分别输出起点、终点各一个分数。问答头一共输出多少个分数？",
    "expected": "对照终端里的输出形状。先在图中找两个峰值，再把更新次数设为 0，观察预训练表示和随机输出头能给出什么。",
    "commands": [
      "$py = 'D:/Anaconda/envs/openmmlab/python.exe'\n& $py lessons/ch15/06_heads.py --guided\n& $py lessons/ch15/06_heads.py --steps 0",
      "& $py exercises/ch15/06_heads.py"
    ],
    "transition": "如果不仅训练输出层，也允许预训练编码器跟着任务改变，会学得更好吗？回到真实 SNLI 验证集上检查。"
  },
  {
    "name": "自然语言推断：微调BERT",
    "short": "BERT 微调",
    "question": "只训练最后一层，和让 BERT 一起学，差别在哪里？",
    "intro": "回到第 15.4 节的句对。把前提与假设放在同一段输入里，用分隔标记和句段编号区分两边。BERT 内部的双向注意力让两句话在编码过程中交换信息。最后只需要从句首向量读出三个类别得分。",
    "caption": "两次实验共用相同的 9600 对训练句子",
    "rows": [
      [
        "参数组",
        "怎样更新"
      ],
      [
        "新分类层",
        "两次都训练，学习率 0.001"
      ],
      [
        "编码器和已有隐藏层",
        "微调组训练，学习率 0.0001"
      ],
      [
        "位置表、原预训练任务头",
        "位置表固定，两个旧任务头不接入"
      ]
    ],
    "title": "手算一个分类头有多少参数",
    "worked": "句首向量经过已有隐藏层后宽度仍为 256。三个类别各需要 256 个权重和 1 个偏置，共 3 × (256 + 1) = 771 个数。冻结旧层时，优化器只更新这些数。",
    "tip": "本节加载教材发布的两层 bert.small，沿用它的 60005 项词表。长度上限 48，预留三个特殊标记。若两句合计超过 45 个词，逐次从较长一句的末尾删词，再补齐。",
    "principle": "先给预训练模型接一个新的三分类层。冻结旧层时，只能改变怎样读取已有表示。微调时，错误还会沿着分类头传回编码器，改变表示本身。旧层使用较小的学习率，给新层更大的调整步幅。",
    "slug": "07_finetune",
    "options": [
      "tune = 1",
      "tune = 0"
    ],
    "readings": [
      {
        "section": "15.7",
        "device": "cuda",
        "option": {
          "tune": 1
        },
        "seed": 1507,
        "torch": "2.4.1+cu121",
        "history": [
          {
            "loss": 1.154235601425171,
            "correct": 299,
            "count": 900,
            "confusion": [
              [
                1,
                266,
                33
              ],
              [
                0,
                278,
                22
              ],
              [
                0,
                280,
                20
              ]
            ]
          },
          {
            "loss": 1.047824740409851,
            "correct": 427,
            "count": 900,
            "confusion": [
              [
                84,
                46,
                170
              ],
              [
                23,
                92,
                185
              ],
              [
                14,
                35,
                251
              ]
            ]
          },
          {
            "loss": 0.8798801898956299,
            "correct": 546,
            "count": 900,
            "confusion": [
              [
                198,
                46,
                56
              ],
              [
                69,
                171,
                60
              ],
              [
                62,
                61,
                177
              ]
            ]
          },
          {
            "loss": 0.8446792960166931,
            "correct": 562,
            "count": 900,
            "confusion": [
              [
                231,
                38,
                31
              ],
              [
                79,
                167,
                54
              ],
              [
                80,
                56,
                164
              ]
            ]
          }
        ],
        "labels": [
          "蕴含",
          "矛盾",
          "中立"
        ],
        "examples": [
          [
            "a child in a red coat is running",
            "a child is running"
          ],
          [
            "a child in a red coat is running",
            "the child is standing still"
          ],
          [
            "a child in a red coat is running",
            "the child is running to school"
          ]
        ],
        "probs": [
          [
            0.8047511577606201,
            0.11485636234283447,
            0.08039240539073944
          ],
          [
            0.3937278091907501,
            0.3165600299835205,
            0.28971219062805176
          ],
          [
            0.20562231540679932,
            0.036309536546468735,
            0.7580681443214417
          ]
        ],
        "change": 0.020505156368017197,
        "trainable": 16482563,
        "train_cut": 65,
        "valid_cut": 8
      },
      {
        "section": "15.7",
        "device": "cuda",
        "option": {
          "tune": 0
        },
        "seed": 1507,
        "torch": "2.4.1+cu121",
        "history": [
          {
            "loss": 1.154235601425171,
            "correct": 299,
            "count": 900,
            "confusion": [
              [
                1,
                266,
                33
              ],
              [
                0,
                278,
                22
              ],
              [
                0,
                280,
                20
              ]
            ]
          },
          {
            "loss": 1.0779178142547607,
            "correct": 363,
            "count": 900,
            "confusion": [
              [
                232,
                52,
                16
              ],
              [
                178,
                97,
                25
              ],
              [
                180,
                86,
                34
              ]
            ]
          },
          {
            "loss": 1.050416350364685,
            "correct": 412,
            "count": 900,
            "confusion": [
              [
                183,
                42,
                75
              ],
              [
                106,
                98,
                96
              ],
              [
                101,
                68,
                131
              ]
            ]
          },
          {
            "loss": 1.052065372467041,
            "correct": 412,
            "count": 900,
            "confusion": [
              [
                249,
                46,
                5
              ],
              [
                159,
                123,
                18
              ],
              [
                165,
                95,
                40
              ]
            ]
          }
        ],
        "labels": [
          "蕴含",
          "矛盾",
          "中立"
        ],
        "examples": [
          [
            "a child in a red coat is running",
            "a child is running"
          ],
          [
            "a child in a red coat is running",
            "the child is standing still"
          ],
          [
            "a child in a red coat is running",
            "the child is running to school"
          ]
        ],
        "probs": [
          [
            0.6116708517074585,
            0.190614715218544,
            0.19771446287631989
          ],
          [
            0.4505012035369873,
            0.23970530927181244,
            0.30979353189468384
          ],
          [
            0.4263782203197479,
            0.24850356578826904,
            0.32511821389198303
          ]
        ],
        "change": 0.0,
        "trainable": 771,
        "train_cut": 65,
        "valid_cut": 8
      }
    ],
    "code": "z = self.encoder(tokens, segments, lengths)\nsummary = self.hidden(z[:,0])\nreturn self.output(summary)",
    "explain": [
      "tokens 给出词号，segments 区分两句，lengths 让注意力忽略补齐的位置。z[:,0] 从批内每一对取句首表示。",
      "输出形状为 [批量, 3]。训练时交叉熵直接接收这三个分数。要核对是否真的更新了旧层，比较训练前后词嵌入权重的最大变化。"
    ],
    "guide": "对角线相加得到 231 + 167 + 164 = 562，准确率约 62.44%。看中立那一行，还有 80 对被判为蕴含，56 对被判为矛盾。判断证据够不够仍然很难。",
    "change": "冻结旧层，再检查中立这一行",
    "contrast": "只训练分类头时词嵌入变化为 0，答对 412/900。改为微调，中立答对数从 40 升到 164，蕴含却从 249 降到 231。总分提高时，各类变化也可能不同。",
    "exercise": "某三分类混淆矩阵对角线是 31、24、25，验证集共 100 对。准确率是多少？填百分数的数值。",
    "expected": "两次都训练三轮，使用相同初始权重和批次顺序。先记下答对数与嵌入最大变化，再关闭微调。",
    "commands": [
      "$py = 'D:/Anaconda/envs/openmmlab/python.exe'\n& $py lessons/ch15/07_finetune.py --guided\n& $py lessons/ch15/07_finetune.py --tune 0",
      "& $py exercises/ch15/07_finetune.py"
    ],
    "transition": "用三个问题回看全章。输入保留了哪些证据？任务要读哪些位置？验证集上哪类错误还最多？至此正文结束，附录从 16.1 开始。"
  }
]
