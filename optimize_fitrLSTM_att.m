function [Mdl2, fMin, Convergence_curve, Loss2, pos] = optimize_fitrLSTM_att(p_train1, train_y_feature_label_norm, p_vaild1, vaild_y_feature_label_norm, num_pop, num_iter, method_mti, max_epoch, min_batchsize, attention_label, attention_head)
% GAOO (Adaptive t-distribution Improved Animated Oat Optimization) for LSTM hyperparameter optimization
% As per paper Section 2.5.2: GAOO algorithm with adaptive t-distribution mutation

pop = num_pop;
M = num_iter;
LB = [1, 2, 2, 0.001];
UB = [4, 100, 100, 0.5];
nvars = length(LB);
fit_fitrensemble1 = @fit_fitrLSTM;

% Only GAOO method is retained as per paper requirement
if strcmp(method_mti, 'GAOO adaptive t-distribution improved AOO') == 1
    [fMin, Mdl, Convergence_curve, pos] = GAOO_GAOO(pop, M, LB, UB, nvars, fit_fitrensemble1, ...
        p_train1, train_y_feature_label_norm, p_vaild1, vaild_y_feature_label_norm, ...
        max_epoch, min_batchsize, attention_label, attention_head);
else
    error('This function only supports GAOO (adaptive t-distribution improved AOO) method as per paper Section 2.5.2');
end

Mdl2 = Mdl.Mdl;
Loss2 = Mdl.Loss;

% Extract optimized hyperparameters
if pos(1) <= 2
    hid_size = round(pos(2));
else
    hid_size = [round(pos(2)), round(pos(3))];
end

% Plot convergence curve
figure
disp('******************************')
disp('Objective function optimization iteration values:')
disp(Convergence_curve)
plot(Convergence_curve, '--p', 'LineWidth', 1.2, 'Color', [160, 123, 194] ./ 255)
xticks([1:length(Convergence_curve)])
title('Optimization Process (GAOO)')
xlabel('Iteration')
ylabel('Fitness')
grid on
set(gca, "FontName", "Times New Roman", "FontSize", 12, "LineWidth", 1.2)
box off
disp('_________________________')
disp('Optimized hyperparameters:')
disp([method_mti, ' optimized LSTM: ', "lstmLayerSizes:", num2str(hid_size), '   dropoutLayer: ', num2str(pos(4))])
disp('_________________________')
end

%% ==================== Fitness Function for LSTM ====================
function [fitness_value, Mdl1] = fit_fitrLSTM(pop, p_train1, train_y_feature_label_norm, p_vaild1, vaild_y_feature_label_norm, max_epoch, min_batchsize, attention_label, attention_head)
% Fitness function for LSTM model training
% Evaluates model performance on validation set (MAE)

if attention_label == 0
    if pop(1) < 2
        layers = [sequenceInputLayer(length(p_train1{1, 1}))               % Input layer
            lstmLayer(round(pop(2)), 'OutputMode', 'last')                  % LSTM layer
            reluLayer                                                        % ReLU activation
            dropoutLayer(pop(4))                                             % Dropout for regularization
            fullyConnectedLayer(1)                                           % Fully connected layer
            regressionLayer];                                                % Regression layer
    elseif pop(1) >= 2
        layers = [sequenceInputLayer(length(p_train1{1, 1}))
            lstmLayer(round(pop(2)), 'OutputMode', 'sequence')
            dropoutLayer(pop(4))
            lstmLayer(round(pop(3)), 'OutputMode', 'last')
            dropoutLayer(pop(4))
            fullyConnectedLayer(1)
            regressionLayer];
    end
else
    % With attention mechanism (not used in paper)
    if pop(1) < 2
        layers = [sequenceInputLayer(length(p_train1{1, 1}))
            lstmLayer(round(pop(2)), 'OutputMode', 'last')
            selfAttentionLayer(attention_head(1), attention_head(2))
            reluLayer
            dropoutLayer(pop(4))
            fullyConnectedLayer(1)
            regressionLayer];
    elseif pop(1) >= 2
        layers = [sequenceInputLayer(length(p_train1{1, 1}))
            lstmLayer(round(pop(2)), 'OutputMode', 'sequence')
            selfAttentionLayer(attention_head(1), attention_head(2))
            dropoutLayer(pop(4))
            lstmLayer(round(pop(3)), 'OutputMode', 'last')
            dropoutLayer(pop(4))
            fullyConnectedLayer(1)
            regressionLayer];
    end
end

% Training options (without plotting for speed)
options = trainingOptions('adam', ...
    'MaxEpochs', max_epoch, ...
    'MiniBatchSize', min_batchsize, ...
    'InitialLearnRate', 0.001, ...
    'ValidationFrequency', 20);

% Train LSTM network
[Mdl, Loss] = trainNetwork(p_train1, train_y_feature_label_norm, layers, options);
Mdl1.Mdl = Mdl;
Mdl1.Loss = Loss;

% Predict on validation set
P_vaild_y_feature_label_norm = predict(Mdl, p_vaild1, "MiniBatchSize", min_batchsize);

% Fitness = Mean Absolute Error (MAE) on validation set
fitness_value = sum(abs(P_vaild_y_feature_label_norm - vaild_y_feature_label_norm)) / length(vaild_y_feature_label_norm);
end

%% ==================== GAOO Algorithm ====================
function [Best_Score, Mdl_best, convergence_curve, Best_X] = GAOO_GAOO(pop_size, iter_max, lb, ub, dim, fhd, ...
    train_x_feature_label_norm, train_y_feature_label_norm, vaild_x_feature_label_norm, vaild_y_feature_label_norm, ...
    max_epoch, min_batchsize, attention_label, attention_head)
% GAOO: Adaptive t-distribution improved Animated Oat Optimization Algorithm
% As per paper Section 2.5.2:
%   - Dynamic nonlinear convergence factor (Equation 10)
%   - Global exploration phase with three strategies (Equations 12-14)
%   - Local exploitation with sine/cosine mutation (Equations 15-19)
%   - Adaptive t-distribution mutation for blind spot coverage (Equation 21)

% Initialize
Best_Score = inf;
convergence_curve = zeros(1, iter_max);

% GAOO specific parameters (as per paper Section 2.5.1)
x = 3 * rand(1, pop_size) / dim;
m = 0.5 * rand(1, pop_size) / dim;
L = pop_size / dim * rand(1, pop_size);
e = m;
g = 9.8 / dim;

% Initialize population within bounds
X = initialization(pop_size, dim, ub, lb);

% Evaluate initial population
for i = 1:pop_size
    [Pop_Fit(i), model{1, i}] = fhd(X(i, :), train_x_feature_label_norm, train_y_feature_label_norm, ...
        vaild_x_feature_label_norm, vaild_y_feature_label_norm, max_epoch, min_batchsize, ...
        attention_label, attention_head);
    if Pop_Fit(i) < Best_Score
        Best_Score = Pop_Fit(i);
        Best_X = X(i, :);
        Mdl_best = model{1, i};
    end
end
convergence_curve(1) = Best_Score;

% Main iteration loop
for t = 1:iter_max
    theta = pi * rand(1, pop_size);
    
    % Dynamic nonlinear convergence factor (Equation 10 in paper)
    c = (1 - t / iter_max)^3;
    
    % Levy flight for enhanced exploration
    P = levy(pop_size, dim, 1.5);

    for i = 1:pop_size
        if rand > 0.5
            % Global exploration phase (r > 0.5 as per paper)
            W = c / pi * (2 * rand(1, dim) - 1) .* ub;
            
            if mod(i, pop_size/10) == 0
                % Move toward center strategy (Equation 12)
                X(i, :) = mean(X) + W;
            elseif mod(i, pop_size/10) == 1
                % Move toward optimum strategy (Equation 13)
                X(i, :) = Best_X + W;
            else
                % Random walk strategy (Equation 14)
                X(i, :) = X(i, :) + W;
            end
        else
            % Local exploitation phase (r <= 0.5 as per paper)
            if rand > 0.6
                % Sine contraction mutation (Equation 15-16)
                A = ub - abs(ub * t * sin(2 * pi * rand) / iter_max);
                R = (m(i) * e(i) + L(i)^2) / dim * unifrnd(-A, A, 1, dim);
                X(i, :) = Best_X + R + c * P(i, :) .* Best_X;
            elseif rand < 0.3
                % Cosine contraction mutation (Equation 17-19)
                k = 0.5 + 0.5 * rand;
                B = ub - abs(ub * t * cos(2 * pi * rand) / iter_max);
                alpha = 1 / pi * exp((randi([0, t]) / iter_max));
                J = 2 * k * x(i)^2 * sin(2 * theta(i)) / m(i) / g * (1 - alpha) / dim * unifrnd(-B, B, 1, dim);
                X(i, :) = Best_X + J + c * P(i, :) .* Best_X;
            else
                % Adaptive t-distribution mutation (Equation 20-21 in paper)
                % Degrees of freedom increases nonlinearly with iteration
                tf = exp((t / iter_max)^2);  % Equation 20
                X(i, :) = Best_X + Best_X .* trnd(tf);  % Equation 21
            end
        end
    end

    % Boundary check
    X = boundaryCheck(X, lb, ub);

    % Evaluate new population
    for i = 1:pop_size
        [Pop_Fit(i), model{1, i}] = fhd(X(i, :), train_x_feature_label_norm, train_y_feature_label_norm, ...
            vaild_x_feature_label_norm, vaild_y_feature_label_norm, max_epoch, min_batchsize, ...
            attention_label, attention_head);

        if Pop_Fit(i) < Best_Score
            Best_Score = Pop_Fit(i);
            Best_X = X(i, :);
            Mdl_best = model{1, i};
        end
    end

    convergence_curve(t) = Best_Score;
end
end

%% ==================== Helper Functions ====================

function [X] = boundaryCheck(X, lb, ub)
% Boundary checking to ensure solutions stay within limits
for i = 1:size(X, 1)
    FU = X(i, :) > ub;
    FL = X(i, :) < lb;
    X(i, :) = (X(i, :) .* (~(FU + FL))) + ub .* FU + lb .* FL;
end
end

function [z] = levy(n, m, beta)
% Levy flight for enhanced exploration
% Used in GAOO algorithm for global search
num = gamma(1 + beta) * sin(pi * beta / 2);
den = gamma((1 + beta) / 2) * beta * 2^((beta - 1) / 2);
sigma_u = (num / den)^(1 / beta);

u = random('Normal', 0, sigma_u, n, m);
v = random('Normal', 0, 1, n, m);
z = u ./ (abs(v).^(1 / beta));
end

function X = initialization(SearchAgents_no, dim, ub, lb)
% Initialize population within search space bounds
Boundary_no = size(ub, 2);

if Boundary_no == 1
    X = rand(SearchAgents_no, dim) .* (ub - lb) + lb;
end

if Boundary_no > 1
    for i = 1:dim
        ub_i = ub(i);
        lb_i = lb(i);
        X(:, i) = rand(SearchAgents_no, 1) .* (ub_i - lb_i) + lb_i;
    end
end
end