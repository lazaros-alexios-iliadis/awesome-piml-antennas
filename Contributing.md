# Contributing

Additions and corrections are welcome.

1. Add or edit a row in 'data/papers.csv'. Required columns: 'section', 'title', 'authors', 'venue', 'year', 'paper_link'.
   Fill 'code_link' only with a public repository you have checked.
2. Use one of the section keys: 'reviews', 'background', 'element', 'array', 'meta', 'em', 'm-reviews', 'pinns', 'operators', 'hybrid', 'arch', 'benchmarks'.
3. Mark the stages where the paper embeds physics with an 'x' in 'stage_problem', 'stage_data', 'stage_architecture', 'stage_loss', 'stage_optimization' (see the taxonomy in the README), and list them in 'stages'. For application studies ('element', 'array', 'meta', 'em'), also fill 'method_family'.
4. Run 'python scripts/build_readme.py' and commit both the CSV and the regenerated 'README.md'.

Inclusion criteria: Please read the README file
