"""posthoc —— v9.19 第九节的事后重算（测试期打开之后，R68、R73–R85）。

在项目根目录运行：python -m posthoc.run --list
所有任务只读原运行目录与缓存，输出写到 data/meta/runs/posthoc/<任务>_<时间>_posthoc/，
并向 data/meta/POSTHOC.json 追加记录。任何任务都不修改锁定文件（calib、exp1、evalstats、make_table1）。
"""
