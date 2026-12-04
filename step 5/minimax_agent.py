"""
Minimax Agent (with Alpha-Beta pruning) for Tic-Tac-Toe.
گام ۵ - الگوریتم اصلی
(کد:عرفان دهستانی)

قرارداد (طبق design_step5.md):
    agent = MinimaxAgent(player=1, use_alpha_beta=True, use_move_order=True)
    action = agent.select_action(env)      # عدد ۰ تا ۸ یا None
    agent.nodes          # تعداد حالت‌های بررسی‌شده در آخرین انتخاب
    agent.total_nodes    # جمع کل حالت‌های بررسی‌شده
    به طور صادقانه در این مرحله از هوش مصنوعی جمینای استفاده شده و بعد از فهمیدن کد کامنت گذازی انجاک دادم
"""

WIN_LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),   # سطرها
    (0, 3, 6), (1, 4, 7), (2, 5, 8),   # ستون‌ها
    (0, 4, 8), (2, 4, 6),              # قطرها
]

# اول وسط، بعد گوشه‌ها، بعد لبه‌ها (حرکت‌های قوی‌تر زودتر امتحان شوند)
SMART_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)
PLAIN_ORDER = (0, 1, 2, 3, 4, 5, 6, 7, 8)

INF = 10 ** 9
MAX_SCORE = 10   # ارزش برد در عمق صفر؛ برد در عمق d برابر 10 - d است


def find_winner(board):
    """برنده‌ی تخته را برمی‌گرداند: 1 یا -1، و اگر کسی نبرده 0."""
    for a, b, c in WIN_LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0


class MinimaxAgent:
    """
    بازیکن هوشمند: همه‌ی ادامه‌های ممکن بازی را بررسی می‌کند و بهترین
    حرکت را برمی‌گرداند. هیچ بخش تصادفی ندارد، پس نتیجه تکرارپذیر است.
    """

    def __init__(self, player=1, use_alpha_beta=True, use_move_order=True):
        if player not in (1, -1):
            raise ValueError("player must be 1 (X) or -1 (O).")

        self.player = player
        self.use_alpha_beta = use_alpha_beta
        self.use_move_order = use_move_order
        self.order = SMART_ORDER if use_move_order else PLAIN_ORDER

        self.nodes = 0          # حالت‌های بررسی‌شده در آخرین انتخاب
        self.total_nodes = 0    # جمع همه‌ی انتخاب‌ها

    # ------------------------------------------------------------------
    def select_action(self, env):
        """بهترین خانه (۰ تا ۸) را برای بازیکن فعلی برمی‌گرداند."""
        legal = env.get_legal_actions()
        if not legal:
            return None

        # روی یک کپی کار می‌کنیم تا تخته‌ی اصلی بازی خراب نشود
        board = [int(v) for v in env.board]
        me = int(env.current_player)

        self.nodes = 0
        best_move = None
        best_value = -INF
        alpha = -INF

        for move in self._ordered_moves(board):
            board[move] = me
            value = self._search(board, -me, me, 1, alpha, INF)
            board[move] = 0

            if value > best_value:       # اگر مساوی بود، اولی می‌ماند
                best_value = value
                best_move = move

            if self.use_alpha_beta:
                alpha = max(alpha, best_value)

        self.total_nodes += self.nodes
        return best_move

    # ------------------------------------------------------------------
    def _ordered_moves(self, board):
        """خانه‌های خالی به ترتیب ثابت."""
        return [i for i in self.order if board[i] == 0]

    def _search(self, board, turn, me, depth, alpha, beta):
        """
        ارزش تخته را از دید بازیکن `me` برمی‌گرداند.
        turn : نوبت چه کسی است (1 یا -1)
        depth: چند حرکت از حالت شروع جستجو گذشته است
        """
        self.nodes += 1

        winner = find_winner(board)
        if winner != 0:
            score = MAX_SCORE - depth
            return score if winner == me else -score

        moves = self._ordered_moves(board)
        if not moves:
            return 0   # تخته پر شد و کسی نبرد: مساوی

        if turn == me:                       # نوبت من: ارزش بیشترین شود
            best = -INF
            for move in moves:
                board[move] = turn
                value = self._search(board, -turn, me, depth + 1, alpha, beta)
                board[move] = 0

                best = max(best, value)
                alpha = max(alpha, best)
                if self.use_alpha_beta and alpha >= beta:
                    break                    # هرس
            return best

        best = INF                           # نوبت حریف: ارزش کمترین شود
        for move in moves:
            board[move] = turn
            value = self._search(board, -turn, me, depth + 1, alpha, beta)
            board[move] = 0

            best = min(best, value)
            beta = min(beta, best)
            if self.use_alpha_beta and alpha >= beta:
                break                        # هرس
        return best
