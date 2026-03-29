"""
🎓 CURRICULUM LEARNING — Gestion de la difficulté progressive
Monte/descend de niveau selon le taux de succès sur une fenêtre glissante.
"""


class CurriculumManager:
    """
    Gestion du curriculum d'apprentissage par renforcement.
    4 niveaux : Débutant → Élève → Avancé → Expert.
    Promotion après 5 succès consécutifs, rétrogradation après 8 échecs.
    """

    LEVELS = [
        {'name': 'Débutant', 'dist': (1.0, 3.0),  'obs_penalty': 1.0, 'step_penalty': 0.005},
        {'name': 'Élève',    'dist': (2.0, 6.0),  'obs_penalty': 1.5, 'step_penalty': 0.008},
        {'name': 'Avancé',   'dist': (4.0, 12.0), 'obs_penalty': 2.0, 'step_penalty': 0.010},
        {'name': 'Expert',   'dist': (6.0, 25.0), 'obs_penalty': 3.0, 'step_penalty': 0.012},
    ]

    def __init__(self):
        self.level          = 0
        self.success_streak = 0
        self.fail_streak    = 0
        self.promote_at     = 5
        self.demote_at      = 8

    @property
    def cfg(self) -> dict:
        return self.LEVELS[self.level]

    def on_success(self):
        self.success_streak += 1
        self.fail_streak     = 0
        if (self.success_streak >= self.promote_at
                and self.level < len(self.LEVELS) - 1):
            self.level += 1
            self.success_streak = 0
            print(f'🎓 Niveau {self.level} : {self.cfg["name"]}')

    def on_failure(self):
        self.fail_streak    += 1
        self.success_streak  = 0
        if self.fail_streak >= self.demote_at and self.level > 0:
            self.level -= 1
            self.fail_streak = 0
            print(f'⬇️  Retour niveau {self.level} : {self.cfg["name"]}')

    def get_level(self) -> int:
        return self.level

    def __repr__(self):
        return (f'CurriculumManager(niveau={self.level},'
                f' nom={self.cfg["name"]},'
                f' streak={self.success_streak}✓/{self.fail_streak}✗)')
