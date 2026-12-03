# Теоретическая часть — ЛР 2
**Студент:** Боврджи Тамим Махер Мохаммед
**Student ID:** 4
**Вариант:** датасет Energy Efficiency

---

## Вопрос 1. Градиент функционала качества

**Обозначения.** $X \in \mathbb{R}^{\ell \times d}$ — матрица объектов (строки $\mathbf{x}_i^\top$), $\mathbf{y} \in \mathbb{R}^{\ell}$ — вектор ответов, $\mathbf{1} \in \mathbb{R}^{\ell}$ — вектор из единиц. Введём невязку на $i$-м объекте:

$$r_i = \langle \boldsymbol{\theta}, \mathbf{x}_i \rangle + \theta_0 - y_i = \sum_{k=1}^{d} \theta_k x_{ik} + \theta_0 - y_i, \qquad Q = \frac{1}{\ell}\sum_{i=1}^{\ell} r_i^2 .$$

### 1.1. Вывод $\partial Q / \partial \theta_j$

**Шаг 1 (линейность производной).** Константа $1/\ell$ и знак суммы выносятся за производную:

$$\frac{\partial Q}{\partial \theta_j} = \frac{1}{\ell}\sum_{i=1}^{\ell} \frac{\partial (r_i^2)}{\partial \theta_j}.$$

**Шаг 2 (правило дифференцирования сложной функции).** $\dfrac{\partial (r_i^2)}{\partial \theta_j} = 2\, r_i \cdot \dfrac{\partial r_i}{\partial \theta_j}$.

**Шаг 3 (производная невязки).** В сумме $\sum_k \theta_k x_{ik}$ от $\theta_j$ зависит только слагаемое с $k = j$; $\theta_0$ и $y_i$ от $\theta_j$ не зависят. Поэтому $\dfrac{\partial r_i}{\partial \theta_j} = x_{ij}$.

**Шаг 4 (результат).**

$$\boxed{\frac{\partial Q}{\partial \theta_j} = \frac{2}{\ell}\sum_{i=1}^{\ell} \left(\langle \boldsymbol{\theta}, \mathbf{x}_i\rangle + \theta_0 - y_i\right) x_{ij}}$$

**Матричная форма.** Вектор невязок $\mathbf{r} = X\boldsymbol{\theta} + \theta_0 \mathbf{1} - \mathbf{y}$. Сумма $\sum_i x_{ij} r_i$ — это $j$-я компонента вектора $X^\top \mathbf{r}$ (скалярное произведение $j$-го столбца $X$ на $\mathbf{r}$). Значит,

$$\boxed{\nabla_{\boldsymbol{\theta}} Q = \frac{2}{\ell}\, X^\top \left(X\boldsymbol{\theta} + \theta_0 \mathbf{1} - \mathbf{y}\right)}, \qquad \frac{\partial Q}{\partial \theta_0} = \frac{2}{\ell}\sum_{i=1}^{\ell} r_i = \frac{2}{\ell}\,\mathbf{1}^\top \mathbf{r}.$$

### 1.2. Эквивалентность записей с $\theta_0$ и с константным признаком

Положим $\tilde{\mathbf{x}}_i = (1, x_{i1}, \ldots, x_{id})^\top$, $\tilde{\boldsymbol{\theta}} = (\theta_0, \theta_1, \ldots, \theta_d)^\top$, т.е. $x_{i0} \equiv 1$. Тогда

$$\langle \tilde{\boldsymbol{\theta}}, \tilde{\mathbf{x}}_i \rangle = \theta_0 \cdot 1 + \sum_{k=1}^{d}\theta_k x_{ik} = \langle \boldsymbol{\theta}, \mathbf{x}_i\rangle + \theta_0 .$$

Левая и правая части равны при любых $\boldsymbol{\theta}, \theta_0, \mathbf{x}_i$, поэтому функции $r_i$, а значит и $Q$, в двух записях совпадают тождественно. Это просто переименование параметров: смещение становится ещё одной координатой вектора параметров, а модель — чисто линейной (без свободного члена) в пространстве, расширенном на единицу.

Вывод из 1.1 для $\tilde X = [\mathbf{1} \mid X] \in \mathbb{R}^{\ell \times (d+1)}$ даёт для любого $j = 0, 1, \ldots, d$:

$$\frac{\partial Q}{\partial \tilde\theta_j} = \frac{2}{\ell}\sum_{i=1}^{\ell} \left(\langle\tilde{\boldsymbol{\theta}}, \tilde{\mathbf{x}}_i\rangle - y_i\right)\tilde x_{ij}, \qquad \nabla Q = \frac{2}{\ell}\tilde X^\top(\tilde X\tilde{\boldsymbol{\theta}} - \mathbf{y}).$$

При $j = 0$ имеем $\tilde x_{i0} = 1$ для всех $i$, и

$$\frac{\partial Q}{\partial \theta_0} = \frac{2}{\ell}\sum_{i=1}^{\ell} r_i \cdot 1 = \frac{2}{\ell}\sum_{i=1}^{\ell}\left(\langle\boldsymbol{\theta},\mathbf{x}_i\rangle + \theta_0 - y_i\right),$$

что в точности совпадает с градиентом по $\theta_0$ из исходной записи (1.1). Следовательно, он — частный случай общей формулы при $j = 0$ и $x_{i0} = 1$.

### 1.3. SGD против полного градиентного спуска

В SGD на шаге берётся один объект $i$ (выбранный равновероятно) и функция потерь $L(\boldsymbol{\theta}, \mathbf{x}_i) = (\langle\boldsymbol{\theta},\mathbf{x}_i\rangle - y_i)^2$ с градиентом $\nabla L = 2 r_i \mathbf{x}_i$. Так как $Q = \frac{1}{\ell}\sum_i L_i$, то $\mathbb{E}_i[\nabla L_i] = \nabla Q$: оценка градиента **несмещённая**, но шумная.

**Что теряется (точность).**
- Градиент по одному объекту имеет ненулевую дисперсию. Направление шага — лишь случайная оценка истинного направления, траектория «зашумлена» и не монотонна по $Q$.
- При постоянном шаге $\eta$ SGD не сходится к точному минимуму, а колеблется в окрестности радиуса порядка $\eta$ (в минимуме $\nabla Q = 0$, но $\nabla L_i \neq 0$ для отдельных $i$). Для сходимости нужно убывающее $\eta_k$ ($\sum \eta_k = \infty$, $\sum \eta_k^2 < \infty$).
- Скорость сходимости по числу шагов у SGD сублинейная ($O(1/k)$ для сильно выпуклой $Q$), тогда как у GD — линейная (геометрическая).

**Что приобретается (скорость обучения).**
- Стоимость шага $O(d)$ вместо $O(\ell d)$: за время одного полного градиента SGD делает $\ell$ обновлений. При большом $\ell$ SGD обычно доходит до приемлемого качества за долю эпохи.
- Не требуется держать в памяти всю выборку (онлайн-обучение, mini-batch), а шум помогает выходить из плоских областей и седловых точек в невыпуклых задачах.
- Компромисс — mini-batch: дисперсия падает как $1/B$, стоимость шага растёт как $B$.

---

## Вопрос 2. Регуляризация L1 и L2

Как обычно, смещение $\theta_0$ не штрафуется (штраф на нём привязывал бы модель к нулю как к началу отсчёта $y$). $Q_\tau = Q + \tau R(\boldsymbol{\theta})$, где $\tau > 0$.

### 2.1. Вид $R$ и добавки к градиенту

**Ridge (L2):** $R(\boldsymbol{\theta}) = \|\boldsymbol{\theta}\|_2^2 = \sum_{j=1}^{d}\theta_j^2$. Так как $\dfrac{\partial}{\partial\theta_j}\theta_j^2 = 2\theta_j$,

$$\frac{\partial Q_\tau}{\partial\theta_j} = \frac{2}{\ell}\sum_{i}r_i x_{ij} + \boxed{2\tau\theta_j}, \qquad \nabla_{\boldsymbol\theta} Q_\tau = \frac{2}{\ell}X^\top\mathbf{r} + 2\tau\boldsymbol\theta .$$

Шаг SGD по объекту $i$:
$$\theta_j \leftarrow \theta_j - \eta\left(2 r_i x_{ij} + 2\tau\theta_j\right) = (1 - 2\eta\tau)\,\theta_j - 2\eta\, r_i x_{ij}.$$
Видно «сжатие» весов (weight decay): на каждом шаге $\theta_j$ умножается на $(1 - 2\eta\tau) < 1$.

**LASSO (L1):** $R(\boldsymbol{\theta}) = \|\boldsymbol{\theta}\|_1 = \sum_{j=1}^{d}|\theta_j|$. При $\theta_j \neq 0$ имеем $\dfrac{\partial|\theta_j|}{\partial\theta_j} = \mathrm{sign}(\theta_j)$, откуда

$$\frac{\partial Q_\tau}{\partial\theta_j} = \frac{2}{\ell}\sum_{i}r_i x_{ij} + \boxed{\tau\,\mathrm{sign}(\theta_j)}, \qquad \theta_j \leftarrow \theta_j - \eta\left(2 r_i x_{ij} + \tau\,\mathrm{sign}(\theta_j)\right).$$

Различие: L2-штраф пропорционален величине веса (малые веса почти не штрафуются), L1-штраф имеет постоянную величину $\tau$ независимо от размера $|\theta_j|$.

### 2.2. Геометрия разреженности

Задача $\min Q_\tau$ эквивалентна (через множители Лагранжа) задаче $\min Q$ при ограничении $R(\boldsymbol\theta) \le t$, где $t$ убывает с ростом $\tau$.

**Изолинии $Q$.** $Q(\boldsymbol\theta) = Q(\hat{\boldsymbol\theta}) + (\boldsymbol\theta - \hat{\boldsymbol\theta})^\top \frac{X^\top X}{\ell}(\boldsymbol\theta - \hat{\boldsymbol\theta})$, где $\hat{\boldsymbol\theta}$ — решение МНК. Это эллипсоиды с общим центром в $\hat{\boldsymbol\theta}$; чем дальше от центра, тем выше значение $Q$.

**Допустимые области.**
- $\|\boldsymbol\theta\|_2^2 \le t$ — шар (в 2D круг) без углов, граница гладкая.
- $\|\boldsymbol\theta\|_1 \le t$ — кросс-политоп (в 2D ромб $|\theta_1| + |\theta_2| \le t$) с **вершинами на осях координат** в точках $(\pm t, 0), (0, \pm t)$.

**Точка касания.** Решение — первая точка, в которой растущий от $\hat{\boldsymbol\theta}$ эллипс касается границы области. В точке касания $\nabla Q = -\lambda\nabla R$ (градиенты коллинеарны).
- Для круга касание возможно в любой точке границы: направление нормали $\boldsymbol\theta/\|\boldsymbol\theta\|$ плавно меняется, и для общего положения эллипса точка касания имеет все координаты ненулевыми. Явно: $\boldsymbol\theta_{\text{ridge}} = (X^\top X + \ell\tau I)^{-1}X^\top\mathbf{y}$ (при центрированных данных) — у вектора нет причин обнуляться.
- Для ромба на гранях нормаль фиксирована $(\pm1,\pm1)$, а в вершине $(t,0)$ нормальный конус — целый угол: субдифференциал $|\theta_1|+|\theta_2|$ там равен $\{(1,s): s\in[-1,1]\}$. Условие касания в вершине выполняется для целого диапазона направлений $\nabla Q$, а именно когда $\left|\partial Q/\partial\theta_2\right| \le \tau$. Эллипс «чаще всего» упирается именно в вершину, где $\theta_2 = 0$.

**Условие оптимальности.** Для L1 в точке $\theta_j = 0$ необходимо и достаточно (при выпуклой $Q$)
$$\left|\frac{\partial Q}{\partial\theta_j}\right| \le \tau,$$
т.е. обнуление происходит на множестве ненулевой меры. Для L2 производная штрафа в нуле равна $0$, поэтому $\theta_j = 0$ требует $\partial Q/\partial\theta_j = 0$ точно — событие нулевой меры.

**Иллюстрация (ортонормированный случай, $X^\top X = \ell I$).** Тогда $Q = \|\boldsymbol\theta - \hat{\boldsymbol\theta}\|^2 + \text{const}$ и покоординатно:
$$\theta_j^{\text{ridge}} = \frac{\hat\theta_j}{1+\tau}\ (\neq 0), \qquad \theta_j^{\text{lasso}} = \mathrm{sign}(\hat\theta_j)\max\!\left(|\hat\theta_j| - \tfrac{\tau}{2},\, 0\right).$$
Ridge только пропорционально сжимает веса, LASSO (мягкая пороговая функция) обнуляет все $|\hat\theta_j| \le \tau/2$.

### 2.3. Поведение при $\tau \to 0$ и $\tau \to +\infty$

**Ridge.** $\boldsymbol\theta(\tau) = (X^\top X + \ell\tau I)^{-1}X^\top\mathbf{y}$ (для центрированных данных).
- $\tau \to 0$: $\boldsymbol\theta \to \hat{\boldsymbol\theta}_{\text{МНК}}$ (если $X^\top X$ вырождена — к решению с минимальной нормой, $X^{+}\mathbf{y}$).
- $\tau \to +\infty$: $\boldsymbol\theta(\tau) \approx \frac{1}{\ell\tau}X^\top\mathbf{y} \to \mathbf{0}$. Все веса стремятся к нулю **асимптотически**, но ни один не становится ровно нулевым при конечном $\tau$. Модель вырождается в константу $\theta_0 = \bar y$.

**LASSO.**
- $\tau \to 0$: $\boldsymbol\theta \to$ решение МНК (при единственности; иначе — одно из решений с минимальной $\ell_1$-нормой).
- $\tau \to +\infty$: из условия $\left|\partial Q/\partial\theta_j\right|_{\boldsymbol\theta=0} \le \tau$ следует, что при
$$\tau \ge \tau_{\max} = \max_j \frac{2}{\ell}\left|\mathbf{x}_j^\top(\mathbf{y} - \bar y\mathbf{1})\right|$$
все $\theta_j = 0$ **ровно**, при конечном $\tau$. При $0 < \tau < \tau_{\max}$ веса обнуляются по очереди (путь регуляризации): чем больше $\tau$, тем меньше ненулевых коэффициентов.

### 2.4. Проблема $\mathrm{sign}(\theta_j)$ при $\theta_j = 0$

Функция $|\theta|$ не дифференцируема в нуле: левая производная $-1$, правая $+1$, градиента не существует, а $\mathrm{sign}(0)$ не определён однозначно. Корректно говорить о **субдифференциале** $\partial|\theta|\big|_{0} = [-1, 1]$.

**На практике:**
1. Берут любой субградиент, чаще всего $\mathrm{sign}(0) := 0$ (так ведёт себя `np.sign`). Это **субградиентный метод**: он работает, но не даёт точных нулей — $\theta_j$ колеблется около нуля с амплитудой порядка $\eta\tau$ (перескакивает через ноль), поэтому разреженность приходится получать порогом по малым значениям.
2. **Проксимальный градиентный спуск (ISTA / soft-thresholding):** шаг разбивают на градиентный по $Q$ и проксимальный для $\tau|\theta|$:
$$\theta_j \leftarrow \mathrm{sign}(z_j)\max\left(|z_j| - \eta\tau,\ 0\right),\qquad z_j = \theta_j - \eta\,\frac{\partial L}{\partial\theta_j}.$$
Это даёт точные нули и сходимость.
3. Альтернативы: координатный спуск, «обрезка» шага у нуля (если шаг меняет знак $\theta_j$, ставят $\theta_j = 0$; cumulative penalty), замена $|\theta|$ гладкой аппроксимацией (например, $\sqrt{\theta^2 + \varepsilon}$).

---

## Вопрос 3. Анализ результатов на своём датасете

**Датасет:** Energy Efficiency, $\ell = 768$ объектов, $d = 8$ признаков (геометрия здания, остекление и т.п.), две целевые переменные: нагрузка на отопление $Y_1$ и на охлаждение $Y_2$, т.е. $Y \in \mathbb{R}^{\ell \times 2}$.

### 3.1. МНК для матричной целевой переменной

Расширим $X$ константным столбцом: $X \in \mathbb{R}^{\ell\times(d+1)}$. Параметры — матрица $\Theta \in \mathbb{R}^{(d+1)\times 2}$, $k$-й столбец $\boldsymbol\theta^{(k)}$ — параметры модели для $Y_k$. Функционал — сумма MSE по двум таргетам, т.е. нормa Фробениуса:

$$Q(\Theta) = \frac{1}{\ell}\|X\Theta - Y\|_F^2 = \frac{1}{\ell}\sum_{i=1}^{\ell}\sum_{k=1}^{2}\left(\langle\boldsymbol\theta^{(k)},\mathbf{x}_i\rangle - y_{ik}\right)^2 = \frac{1}{\ell}\operatorname{tr}\!\left[(X\Theta - Y)^\top(X\Theta - Y)\right].$$

**Вывод.** Пусть $E = X\Theta - Y$. Дифференциал: $dQ = \frac{1}{\ell}\operatorname{tr}\left(dE^\top E + E^\top dE\right) = \frac{2}{\ell}\operatorname{tr}\left(E^\top X\,d\Theta\right)$, так как $dE = X\,d\Theta$ и $\operatorname{tr}(A) = \operatorname{tr}(A^\top)$. По определению градиента $dQ = \operatorname{tr}\left((\nabla_\Theta Q)^\top d\Theta\right)$, поэтому

$$\nabla_\Theta Q = \frac{2}{\ell}X^\top(X\Theta - Y).$$

(Для каждого столбца это согласуется с формулой из Q1: $(\nabla_\Theta Q)_{\cdot k} = \frac{2}{\ell}X^\top(X\boldsymbol\theta^{(k)} - \mathbf{y}_k)$.)

Из условия $\dfrac{\partial Q}{\partial\Theta} = 0$ получаем нормальные уравнения $X^\top X\,\Theta = X^\top Y$, откуда при $\operatorname{rank}X = d+1$ (матрица $X^\top X$ обратима)

$$\boxed{\hat\Theta = (X^\top X)^{-1}X^\top Y = X^{+}Y}.$$

Гессиан $Q$ по каждому столбцу равен $\frac{2}{\ell}X^\top X \succ 0$ при полном ранге столбцов, поэтому найденная стационарная точка — единственный глобальный минимум. Если ранг неполный (например, из-за линейной зависимости признаков), используют псевдообратную $X^{+}$ (решение с минимальной нормой).

Практически: $\hat\Theta$ получается за одно разложение $X$, а столбцы $\hat\Theta = [\hat{\boldsymbol\theta}^{(1)}\ \hat{\boldsymbol\theta}^{(2)}]$ равны решениям двух отдельных МНК-задач для $Y_1$ и $Y_2$.

### 3.2. Две независимые модели и одна совместная

**Для MSE результат одинаков.** Раскроем сумму по таргетам:
$$Q(\Theta) = \frac{1}{\ell}\|X\boldsymbol\theta^{(1)} - \mathbf{y}_1\|^2 + \frac{1}{\ell}\|X\boldsymbol\theta^{(2)} - \mathbf{y}_2\|^2 = Q_1(\boldsymbol\theta^{(1)}) + Q_2(\boldsymbol\theta^{(2)}).$$
Слагаемые зависят от непересекающихся наборов переменных, поэтому минимум суммы достигается при одновременной минимизации каждого слагаемого. Следовательно, совместное решение $\hat\Theta = (X^\top X)^{-1}X^\top Y$ и две отдельные модели совпадают (то же верно и для градиентов: $\nabla_\Theta Q$ — это два независимых градиента в разных столбцах). Заметим, что даже сильная корреляция $Y_1$ и $Y_2$ ничего не меняет: линейная модель не использует связь между таргетами.

**При регуляризации результат может различаться,** если штраф *связывает* таргеты или если гиперпараметры выбираются неодинаково:

1. **Штраф, не разделяющийся по столбцам.** Для $R(\Theta) = \|\Theta\|_F^2 = \sum_k\|\boldsymbol\theta^{(k)}\|^2$ (Ridge) или поэлементного $\sum_{j,k}|\Theta_{jk}|$ (LASSO) задача по-прежнему разделяется по столбцам, и решения совпадают при **одном и том же** $\tau$: $\hat{\boldsymbol\theta}^{(k)} = (X^\top X + \ell\tau I)^{-1}X^\top\mathbf{y}_k$. Но для связывающих штрафов, например групповой LASSO по строкам $\sum_j\|\Theta_{j\cdot}\|_2$ (заставляет оба таргета использовать один и тот же набор признаков) или ядерной нормы $\|\Theta\|_*$ (низкоранговая структура), совместная модель даёт другой результат, и именно в этом заключается смысл совместного обучения.
2. **Разные $\tau$.** Две независимые модели позволяют подобрать свой $\tau_1, \tau_2$ (по кросс-валидации для каждого таргета), а совместная модель с единым $\tau$ вынуждена брать один компромиссный коэффициент. Из-за разного масштаба и шума $Y_1$ и $Y_2$ оптимальные $\tau_k$ различаются, а в суммарном функционале таргет с большей дисперсией доминирует.
3. Если в SGD используется один общий шаг $\eta$ и общее число эпох для обоих таргетов, траектории по столбцам по-прежнему независимы, но сходимость по более «плохо обусловленному» таргету определяет общий критерий остановки.

---
