%% ========================================================================
%% Prediction of Shield Tunneling Advance Rate via Q-Learning Enhanced 
%% Dynamic Weighted Stacking Ensemble
%% ========================================================================

clc;clear;close all;	

%% ========================== Data Loading ================================
% Load shield tunneling data from Shenzhen-Shanwei intercity railway
% Section 9 right line, rings 635-813, TBM mode in moderately weathered granite
% Total: 10,212 datasets
load('data.mat')  % Replace with actual data file

random_seed = G_out_data.random_seed;  % Random seed set by interface
rng(43)  % Fixed random number seed

% Read data from path
data_str = G_out_data.data_path_str;
dataO = readtable(data_str, 'VariableNamingRule', 'preserve');
data1 = dataO(:, 2:end);
test_data = table2cell(dataO(1, 2:end));

%% ====================== Data Type Identification ========================
for i = 1:length(test_data)
    if ischar(test_data{1,i}) == 1
        index_la(i) = 1;     % Char type
    elseif isnumeric(test_data{1,i}) == 1
        index_la(i) = 2;     % Double type
    else
        index_la(i) = 0;     % Other types
    end
end

index_char = find(index_la == 1);
index_double = find(index_la == 2);

%% ====================== Numerical Data Processing =======================
if length(index_double) >= 1
    data_numshuju = table2array(data1(:, index_double));
    index_double1 = index_double;
    
    index_double1_index = 1:size(data_numshuju, 2);
    data_NAN = isnan(data_numshuju);    % Find missing values by column
    num_NAN_ROW = sum(data_NAN);
    index_NAN = num_NAN_ROW > round(0.2 * size(data1, 1));
    index_double1(index_NAN == 1) = [];
    index_double1_index(index_NAN == 1) = [];
    
    data_numshuju1 = data_numshuju(:, index_double1_index);
    data_NAN1 = isnan(data_numshuju1);  % Find missing values by row
    num_NAN__COL = sum(data_NAN1');
    index_NAN1 = num_NAN__COL > 0;
    index_double2_index = 1:size(data_numshuju, 1);
    index_double2_index(index_NAN1 == 1) = [];
    
    data_numshuju2 = data_numshuju1(index_double2_index, :);
    index_need_last = index_double1;
else
    index_need_last = [];
    data_numshuju2 = [];
end

%% ====================== Categorical Data Processing =====================
data_shuju = [];

if length(index_char) >= 1
    for j = 1:length(index_char)
        data_get = table2array(data1(index_double2_index, index_char(j)));
        data_label = unique(data_get);
        if j == length(index_char)
            data_label_str = data_label;
        end
        
        for NN = 1:length(data_label)
            idx = find(ismember(data_get, data_label{NN, 1}));
            data_shuju(idx, j) = NN;
        end
    end
end

label_all_last = [index_char, index_need_last];
[~, label_max] = max(label_all_last);

if label_max == length(label_all_last)
    str_label = 0;  % Flag indicating whether output is categorical
    data_all_last = [data_shuju, data_numshuju2];
    label_all_last = [index_char, index_need_last];
else
    str_label = 1;
    data_all_last = [data_numshuju2, data_shuju];
    label_all_last = [index_need_last, index_char];
end

data = data_all_last;
data_biao_all = data1.Properties.VariableNames;

for j = 1:length(label_all_last)
    data_biao{1, j} = data_biao_all{1, label_all_last(j)};
end

%% ====================== Outlier Detection ===============================
% Using sliding window Isolation Forest as per paper Section 3.2.1
unique_index_ab = G_out_data.unique_index_ab;
data(:, unique_index_ab) = [];
label_all_last(unique_index_ab) = [];
data_biao1 = data_biao;
data_biao1(unique_index_ab) = [];

detect_label = 5;
[data, index_ab_unique] = abnorm_detect(data, data_biao1, detect_label);

%% ====================== Feature Selection ===============================
% Relief algorithm for feature selection as per paper Section 3.3
% Paper selects top 10 features with positive Relief values
A_data1 = data;

select_feature_num = 10;   % Number of features selected (matches paper: 10 features)
index_name = data_biao1;
print_index_name = [];

% ReliefF algorithm with k=10 nearest neighbors (as per paper)
[~, imp] = relieff(A_data1(:, 1:end-1), A_data1(:, end), 10);
y_index = index_name;
x_index = index_name;

figure;
bar_plot_f = bar(imp);    % Feature importance bar plot
bar_plot_f.FaceColor = 'flat';
color_get = G_out_data.color_get;

for i = 1:length(imp)
    bar_plot_f.CData(i, :) = [color_get(1 + i * (floor(length(color_get)/length(imp)) - 1), :)];
end

index_name_plot = data_biao1(1:end-1);
title('Relief Feature Importance');
ylabel('Predictor importance estimates');
xlabel('Predictors');
xticks([1:length(imp)])
xticklabels(index_name_plot)
h = gca;
h.TickLabelInterpreter = 'none';

[sort_value, sort_feature] = sort(imp, 'descend');
index_name = data_biao1;
feature_need_last = sort_feature(1:select_feature_num);

for NN = 1:length(feature_need_last)
    print_index_name{1, NN} = index_name{1, feature_need_last(NN)};
end

disp('Selected features:');
disp(print_index_name);
data_select = [A_data1(:, feature_need_last), A_data1(:, end)];  % Data after feature selection

for NN1 = 1:length(sort_value)
    feature_name{NN1, 1} = index_name{1, sort_feature(NN1)};
end

feature_value = sort_value';
print_index_table = table(feature_name, feature_value);
disp('Feature importance ranking:');
disp(print_index_table);

%% ====================== Data Splitting ==================================
% Training : Validation : Test = 8:1:1 as per paper Section 3.4.1
x_feature_label = data_select(:, 1:end-1);    % X features
y_feature_label = data_select(:, end);        % Y labels
index_label1 = 1:(size(x_feature_label, 1));
index_label = G_out_data.spilt_label_data;

if isempty(index_label)
    index_label = index_label1;
end

spilt_ri = G_out_data.spilt_rio;  % Split ratio [training, validation, test]
train_num = round(spilt_ri(1)/(sum(spilt_ri)) * size(x_feature_label, 1));      % Number of training samples
vaild_num = round((spilt_ri(1)+spilt_ri(2))/(sum(spilt_ri)) * size(x_feature_label, 1)); % Number of validation samples

% Training, validation, test sets
train_x_feature_label = x_feature_label(index_label(1:train_num), :);
train_y_feature_label = y_feature_label(index_label(1:train_num), :);
vaild_x_feature_label = x_feature_label(index_label(train_num+1:vaild_num), :);
vaild_y_feature_label = y_feature_label(index_label(train_num+1:vaild_num), :);
test_x_feature_label = x_feature_label(index_label(vaild_num+1:end), :);
test_y_feature_label = y_feature_label(index_label(vaild_num+1:end), :);

%% ====================== Z-score Normalization ===========================
% As per paper Section 3.4.2
% Training set
x_mu = mean(train_x_feature_label);
x_sig = std(train_x_feature_label);
train_x_feature_label_norm = (train_x_feature_label - x_mu) ./ x_sig;
y_mu = mean(train_y_feature_label);
y_sig = std(train_y_feature_label);
train_y_feature_label_norm = (train_y_feature_label - y_mu) ./ y_sig;

% Validation set
vaild_x_feature_label_norm = (vaild_x_feature_label - x_mu) ./ x_sig;
vaild_y_feature_label_norm = (vaild_y_feature_label - y_mu) ./ y_sig;

% Test set
test_x_feature_label_norm = (test_x_feature_label - x_mu) ./ x_sig;
test_y_feature_label_norm = (test_y_feature_label - y_mu) ./ y_sig;

%% ====================== Hyperparameter Settings =========================
% GAOO parameters as per paper Section 2.5 and Table 2
num_pop = 20;          % Population size (paper: 20)
num_iter = 50;         % Maximum iterations (paper: 50)
method_mti = 'GAOO adaptive t-distribution improved AOO';   % Optimization method
BO_iter = 50;          % Bayesian optimization iterations
min_batchsize =20;   % Batch size
max_epoch =50;     % Maximum epochs
hidden_size = G_out_data.hidden_size1; % Hidden size
data_biao2 = G_out_data.data_biao2;

%% ====================== Base Model Training =============================
% RF, MLP, LSTM with GAOO optimization as per paper Section 3.5

t1 = clock;
disp('Optimizing RF-MLP-LSTM-Stacking regression');

% Prepare cell array inputs for LSTM
for i = 1:size(train_x_feature_label, 1)
    p_train1{i, 1} = (train_x_feature_label_norm(i, :))';
end
for i = 1:size(test_x_feature_label, 1)
    p_test1{i, 1} = (test_x_feature_label_norm(i, :))';
end
for i = 1:size(vaild_x_feature_label, 1)
    p_vaild1{i, 1} = (vaild_x_feature_label_norm(i, :))';
end

attention_label = 0;
attention_head = 0;

% Train Random Forest (RF) with GAOO optimization
% Optimized hyperparameters: NumTrees=102, MinLeafSize=1
[Model_RF, fitness1] = optimize_fitrtreebag1(train_x_feature_label_norm, ...
    train_y_feature_label_norm, vaild_x_feature_label_norm, ...
    vaild_y_feature_label_norm, num_pop, num_iter, method_mti);

% Train MLP with GAOO optimization
% Optimized hyperparameters: 2 layers, [22, 22] neurons
[Model_MLP, fitness2] = optimize_fitrMLP(train_x_feature_label_norm, ...
    train_y_feature_label_norm, vaild_x_feature_label_norm, ...
    vaild_y_feature_label_norm, num_pop, num_iter, method_mti);

% Train LSTM with GAOO optimization
% Optimized hyperparameters: HiddenUnits=100, DropoutRate=0.001
[Model_LSTM, ~, fitness3, Loss, pop] = optimize_fitrLSTM_att(p_train1, ...
    train_y_feature_label_norm, p_vaild1, vaild_y_feature_label_norm, ...
    num_pop, num_iter, method_mti, max_epoch, min_batchsize, ...
    attention_label, attention_head);

%% ====================== Base Model Predictions ==========================
% Training predictions
y_train_predict_norm_RF = predict(Model_RF, train_x_feature_label_norm);
y_train_predict_norm_MLP = predict(Model_MLP, train_x_feature_label_norm);
y_train_predict_norm_LSTM = predict(Model_LSTM, p_train1);

% Validation predictions
y_vaild_predict_norm_RF = predict(Model_RF, vaild_x_feature_label_norm);
y_vaild_predict_norm_MLP = predict(Model_MLP, vaild_x_feature_label_norm);
y_vaild_predict_norm_LSTM = predict(Model_LSTM, p_vaild1);

% Test predictions
y_test_predict_norm_RF = predict(Model_RF, test_x_feature_label_norm);
y_test_predict_norm_MLP = predict(Model_MLP, test_x_feature_label_norm);
y_test_predict_norm_LSTM = predict(Model_LSTM, p_test1);

% Stacking features (predictions from base models)
y_stacking_train_norm = [y_train_predict_norm_RF, y_train_predict_norm_MLP, y_train_predict_norm_LSTM];
y_stacking_vaild_norm = [y_vaild_predict_norm_RF, y_vaild_predict_norm_MLP, y_vaild_predict_norm_LSTM];
y_stacking_test_norm = [y_test_predict_norm_RF, y_test_predict_norm_MLP, y_test_predict_norm_LSTM];

%% ====================== Q-Learning Meta-Learner =========================
% As per paper Section 4: Q-Learning based dynamic weighted Stacking
base_model_label = {'RF', 'MLP', 'LSTM'};
stacking_method_label = G_out_data.stacking_label;
numStates = 4;           % K-means clusters as per paper (K=4, Table 3)
MaxEpisodes = 45;        % Maximum episodes (paper: 45)

[Model_weight, y_train_predict_norm, y_vaild_predict_norm, ...
    y_test_predict_norm, Model_Data] = stacking_method(y_stacking_train_norm, ...
    y_stacking_vaild_norm, y_stacking_test_norm, vaild_y_feature_label_norm, ...
    stacking_method_label, base_model_label, numStates, MaxEpisodes);

% Save models
Mdl{1, 1} = Model_RF;
Mdl{1, 2} = Model_MLP;
Mdl{1, 3} = Model_LSTM;
Mdl{1, 4} = Model_weight;
Mdl{1, 5} = stacking_method_label;

%% ====================== Computation Time ================================
t2 = clock;
Time = t2(3)*3600*24 + t2(4)*3600 + t2(5)*60 + t2(6) - ...
       (t1(3)*3600*24 + t1(4)*3600 + t1(5)*60 + t1(6));

%% ====================== Inverse Normalization ===========================
y_train_predict = y_train_predict_norm * y_sig + y_mu;
y_vaild_predict = y_vaild_predict_norm * y_sig + y_mu;
y_test_predict = y_test_predict_norm * y_sig + y_mu;

%% ====================== Performance Metrics =============================
% Calculate MAE, MAPE, MSE, RMSE, R^2 as per paper Section 4.4.1
train_y = train_y_feature_label;
disp('***************************************************************************************************************')
train_MAE = sum(abs(y_train_predict - train_y)) / length(train_y);
disp(['Training Set MAE: ', num2str(train_MAE)])
train_MAPE = sum(abs((y_train_predict - train_y) ./ train_y)) / length(train_y);
disp(['Training Set MAPE: ', num2str(train_MAPE)])
train_MSE = (sum(((y_train_predict - train_y)).^2) / length(train_y));
disp(['Training Set MSE: ', num2str(train_MSE)])
train_RMSE = sqrt(sum(((y_train_predict - train_y)).^2) / length(train_y));
disp(['Training Set RMSE: ', num2str(train_RMSE)])
train_R2 = 1 - (norm(train_y - y_train_predict)^2 / norm(train_y - mean(train_y))^2);
disp(['Training Set R-squared: ', num2str(train_R2)])

vaild_y = vaild_y_feature_label;
disp('***************************************************************************************************************')
vaild_MAE = sum(abs(y_vaild_predict - vaild_y)) / length(vaild_y);
disp(['Validation Set MAE: ', num2str(vaild_MAE)])
vaild_MAPE = sum(abs((y_vaild_predict - vaild_y) ./ vaild_y)) / length(vaild_y);
disp(['Validation Set MAPE: ', num2str(vaild_MAPE)])
vaild_MSE = (sum(((y_vaild_predict - vaild_y)).^2) / length(vaild_y));
disp(['Validation Set MSE: ', num2str(vaild_MSE)])
vaild_RMSE = sqrt(sum(((y_vaild_predict - vaild_y)).^2) / length(vaild_y));
disp(['Validation Set RMSE: ', num2str(vaild_RMSE)])
vaild_R2 = 1 - (norm(vaild_y - y_vaild_predict)^2 / norm(vaild_y - mean(vaild_y))^2);
disp(['Validation Set R-squared: ', num2str(vaild_R2)])

test_y = test_y_feature_label;
disp('***************************************************************************************************************')
test_MAE = sum(abs(y_test_predict - test_y)) / length(test_y);
disp(['Test Set MAE: ', num2str(test_MAE)])
test_MAPE = sum(abs((y_test_predict - test_y) ./ test_y)) / length(test_y);
disp(['Test Set MAPE: ', num2str(test_MAPE)])
test_MSE = (sum(((y_test_predict - test_y)).^2) / length(test_y));
disp(['Test Set MSE: ', num2str(test_MSE)])
test_RMSE = sqrt(sum(((y_test_predict - test_y)).^2) / length(test_y));
disp(['Test Set RMSE: ', num2str(test_RMSE)])
test_R2 = 1 - (norm(test_y - y_test_predict)^2 / norm(test_y - mean(test_y))^2);
disp(['Test Set R-squared: ', num2str(test_R2)])

% Combined validation + test set metrics
test_y1 = [vaild_y_feature_label; test_y_feature_label];
y_test_predict1 = [y_vaild_predict; y_test_predict];
disp('***************************************************************************************************************')
test1_MAE = sum(abs(y_test_predict1 - test_y1)) / length(test_y1);
disp(['Validation+Test Set MAE: ', num2str(test1_MAE)])
test1_MAPE = sum(abs((y_test_predict1 - test_y1) ./ test_y1)) / length(test_y1);
disp(['Validation+Test Set MAPE: ', num2str(test1_MAPE)])
test1_MSE = (sum(((y_test_predict1 - test_y1)).^2) / length(test_y1));
disp(['Validation+Test Set MSE: ', num2str(test1_MSE)])
test1_RMSE = sqrt(sum(((y_test_predict1 - test_y1)).^2) / length(test_y1));
disp(['Validation+Test Set RMSE: ', num2str(test1_RMSE)])
test1_R2 = 1 - sum((test_y1 - y_test_predict1).^2) / sum((test_y1 - mean(test_y1)).^2);
disp(['Validation+Test Set R-squared: ', num2str(test1_R2)])
disp(['Algorithm Run Time (seconds): ', num2str(Time)])

%% ====================== SHAP Analysis ===================================
% As per paper Section 5: SHAP for model interpretability
num_set = 200;   % Number of samples for SHAP analysis

if size(test_x_feature_label_norm, 1) > num_set
    num_sample_get = num_set;
    listshap_sample = round(1:size(test_x_feature_label_norm, 1)/num_sample_get:size(test_x_feature_label_norm, 1));
else
    listshap_sample = 1:size(test_x_feature_label_norm, 1);
end

num_sample_get_train = length(listshap_sample) * 4;

if size(train_x_feature_label_norm, 1) < num_sample_get_train
    num_sample_get_train = size(train_x_feature_label_norm, 1);
end

listshap_sample_train = round(1:size(train_x_feature_label_norm, 1)/num_sample_get_train:size(train_x_feature_label_norm, 1));
LimePredict_symble = G_out_data.LimePredict_symble;
others = G_out_data.others;
myPredict = @(x) LimePredict1(Mdl, x, LimePredict_symble, others);

shapValues = [];
explainer = shapley(myPredict, train_x_feature_label_norm(listshap_sample_train, :), ...
    'QueryPoint', test_x_feature_label_norm(listshap_sample, :), 'MaxNumSubsets', 200);

% Extract and align SHAP matrix
ShapleyValues1 = explainer.ShapleyValues;
raw_shapValues = table2array(ShapleyValues1(:, 2:end));
feature_names_out = string(table2cell(ShapleyValues1(:, 1)));

if all(startsWith(feature_names_out, 'x')) && ~isnan(str2double(extractAfter(feature_names_out(1), 'x')))
    current_order = zeros(length(feature_names_out), 1);
    for k = 1:length(feature_names_out)
        num_str = regexp(feature_names_out(k), '\d+', 'match');
        current_order(k) = str2double(num_str{1});
    end
    [~, sort_idx] = sort(current_order);
    raw_shapValues_sorted = raw_shapValues(sort_idx, :);
else
    raw_shapValues_sorted = raw_shapValues;
end
shapValues = raw_shapValues_sorted';  % Transpose to (samples × features)

% Use selected feature names from ReliefF
if exist('print_index_name', 'var') && length(print_index_name) == size(shapValues, 2)
    index_name_plot = print_index_name;
else
    index_name_plot = G_out_data.index_name_plot;
end

% Initialize color matrix
num_samples = length(listshap_sample);
num_features = size(test_x_feature_label_norm, 2);
color_shap1 = zeros(num_samples, num_features);

color_get = G_out_data.color_get;
figure('Position', [200, 200, 800, 400])
X_get = 1:size(shapValues, 2);
X_get1 = repmat(X_get, size(shapValues, 1), 1);

% Calculate color mapping
for n = 1:num_features
    train_x_shap = test_x_feature_label_norm(listshap_sample, n);
    train_x_shap1 = train_x_shap;
    
    c_index = train_x_shap - min(train_x_shap1);
    
    if max(c_index) == 0
        c_index1 = ones(num_samples, 1);
    else
        c_index1 = ceil(c_index / max(c_index) * length(color_get)) + 1;
        c_index1 = max(1, min(c_index1, length(color_get)));
    end
    
    if any(isnan(c_index1))
        c_index1 = ones(num_samples, 1);
    end
    
    color_shap1(:, n) = c_index1;
end

shapValues_imptance = mean(abs(shapValues));
[shapValues_imptance1, shapValues_sort] = sort(shapValues_imptance, 'descend');
yline(0, '-', 'LineWidth', 1.1, 'Color', [0.6, 0.6, 0.6]);
hold on

% Plot SHAP bee swarm plot (Figure 10 in paper)
for i = 1:size(shapValues, 2)
    current_color = color_shap1(:, shapValues_sort(i));
    s(i) = swarmchart(X_get1(:, i), shapValues(:, shapValues_sort(i)), 15, ...
        current_color, 'filled', 'MarkerFaceAlpha', 0.5, 'MarkerEdgeAlpha', 0.5);
    hold on
    s(i).XJitterWidth = 0.7;
end

colormap(color_get)
cbtick = linspace(1, 256, 2);
colorbar_index = colorbar('Ticks', cbtick, 'TickLabels', {'Low', 'High'});
colorbar_index.Label.String = 'Feature value';
colorbar_index.Label.FontSize = 12;
xticks(1:size(shapValues, 2))
xticklabels(index_name_plot(shapValues_sort))
set(gca, 'LineWidth', 1.2)
ylabel('SHAP value (impact on model output)')

% Plot SHAP importance bar chart
figure('Position', [200, 200, 600, 350]);
bar_plot_f = bar(shapValues_imptance1);
bar_plot_f.FaceColor = 'flat';

if length(shapValues_imptance1) > 0
    color_step = floor(length(color_get) / length(shapValues_imptance1));
    if color_step < 1
        color_step = 1;
    end
    for i = 1:length(shapValues_imptance1)
        color_idx = 1 + (i-1) * color_step;
        color_idx = min(color_idx, length(color_get));
        bar_plot_f.CData(i, :) = color_get(color_idx, :);
    end
end

xticks([1:length(shapValues_imptance1)])
xticklabels(index_name_plot(shapValues_sort))
title('SHAP Feature Importance')
ylabel('Mean |SHAP value|')
xlabel('Features')

featureNames = index_name_plot;
targetVarName = data_biao1{1, end};
SHAP_test_x_feature_label = test_x_feature_label_norm(listshap_sample, :) .* x_sig + x_mu;
SHAP_test_y_feature_label = test_y_feature_label(listshap_sample, :);
feature_show_max = 12;
[shapValues1] = SHAP_Optimized_plot(shapValues, SHAP_test_x_feature_label, ...
    SHAP_test_y_feature_label, featureNames, targetVarName, color_get, feature_show_max);

%% ====================== GAM Analysis ====================================
% Generalized Additive Model for nonlinear relationship analysis
% As per paper Section 5.2
if exist('print_index_name', 'var') && length(print_index_name) == size(test_x_feature_label_norm, 2)
    index_name_plot1 = print_index_name;
else
    index_name_plot1 = G_out_data.index_name_plot1;
end

color_get = G_out_data.color_get;
LimePredict_symble = G_out_data.LimePredict_symble;
others = G_out_data.others;
PDPxlabel = G_out_data.PDPxlabel;

[PDP_one_dimension_plot, PDP_two_dimension_plot] = PDP_Predict1(Mdl, ...
    test_x_feature_label_norm, test_y_feature_label_norm, x_mu, x_sig, ...
    y_mu, y_sig, LimePredict_symble, others, index_name_plot1, PDPxlabel, color_get);

%% ====================== Visualization ===================================
color_list = G_out_data.color_list;
rand_list1 = G_out_data.rand_list1;
Line_Width = G_out_data.Line_Width;
makesize = G_out_data.makesize;
yang_str2 = G_out_data.yang_str2;
yang_str3 = G_out_data.yang_str3;
kuang_width = G_out_data.kuang_width;
show_num = G_out_data.show_num;
show_num1 = G_out_data.show_num1;
show_num2 = G_out_data.show_num2;
FontName = G_out_data.FontName;
FontSize = G_out_data.FontSize;
xlabel1 = G_out_data.xlabel1;
ylabel1 = G_out_data.ylabel1;
title1 = G_out_data.title1;
legend1 = G_out_data.legend1;
box1 = G_out_data.box1;
le_kuang = G_out_data.le_kuang;
grid1 = G_out_data.grid1;
yang_fu3_ku = G_out_data.yang_fu3_ku;
color_index = G_out_data.color_index;
yangsi_idnex = G_out_data.yangsi_idnex;

% Training set scatter plot (Figure 9 in paper)
figure_density(color_index, y_train_predict, train_y_feature_label, 'train')
figure('Position', [200, 200, 600, 350]);
XX = 1:length(train_y_feature_label);
index_show = 1:show_num2;

plot(gca, XX(index_show), train_y_feature_label(index_show), yang_str2{1, 3}, ...
    'Color', color_list(rand_list1(1), :), 'LineWidth', Line_Width(1))
hold(gca, 'on')
plot(gca, XX(index_show), y_train_predict(index_show), yang_str3{1, 1}, ...
    'Color', color_list(rand_list1(2), :), 'LineWidth', Line_Width(1), 'MarkerSize', makesize)
hold(gca, 'on')

set(gca, 'FontSize', FontSize, 'LineWidth', kuang_width, 'FontName', FontName)
xlabel(gca, xlabel1)
ylabel(gca, ylabel1)
title(gca, 'Training Set Results')
legend(gca, legend1)
box(gca, box1)
legend(gca, le_kuang)
grid(gca, grid1)

% Validation set scatter plot
figure_density(color_index, y_vaild_predict, vaild_y_feature_label, 'valid')
figure('Position', [200, 200, 600, 350]);
XX = 1:length(vaild_y_feature_label);
index_show = 1:show_num1;

plot(gca, XX(index_show), vaild_y_feature_label(index_show), yang_str2{1, 3}, ...
    'Color', color_list(rand_list1(1), :), 'LineWidth', Line_Width(1))
hold(gca, 'on')
plot(gca, XX(index_show), y_vaild_predict(index_show), yang_str3{1, 1}, ...
    'Color', color_list(rand_list1(2), :), 'LineWidth', Line_Width(1), 'MarkerSize', makesize)
hold(gca, 'on')

set(gca, 'FontSize', FontSize, 'LineWidth', kuang_width, 'FontName', FontName)
xlabel(gca, xlabel1)
ylabel(gca, ylabel1)
title(gca, 'Validation Set Results')
legend(gca, legend1)
box(gca, box1)
legend(gca, le_kuang)
grid(gca, grid1)

% Test set scatter plot
figure_density(color_index, y_test_predict, test_y_feature_label, 'test')
figure('Position', [200, 200, 600, 350]);
XX = 1:length(test_y_feature_label);
index_show = 1:show_num;

plot(gca, XX(index_show), test_y_feature_label(index_show), yang_str2{1, 3}, ...
    'Color', color_list(rand_list1(1), :), 'LineWidth', Line_Width(1))
hold(gca, 'on')
plot(gca, XX(index_show), y_test_predict(index_show), yang_str3{1, 1}, ...
    'Color', color_list(rand_list1(2), :), 'LineWidth', Line_Width(1), 'MarkerSize', makesize)
hold(gca, 'on')

set(gca, 'FontSize', FontSize, 'LineWidth', kuang_width, 'FontName', FontName)
xlabel(gca, xlabel1)
ylabel(gca, ylabel1)
title(gca, 'Test Set Results')
legend(gca, legend1)
box(gca, box1)
legend(gca, le_kuang)
grid(gca, grid1)

% Combined validation+test set scatter plot
test_y_feature_label1 = test_y1;
XX = 1:length(test_y_feature_label1);
index_show = 1:show_num1+show_num;

figure_density(color_index, y_test_predict1, test_y_feature_label1, 'valid+test')
figure('Position', [200, 200, 600, 350]);

plot(gca, XX(index_show), test_y_feature_label1(index_show), yang_str2{1, 3}, ...
    'Color', color_list(rand_list1(1), :), 'LineWidth', Line_Width(1))
hold(gca, 'on')
plot(gca, XX(index_show), y_test_predict1(index_show), yang_str3{1, 1}, ...
    'Color', color_list(rand_list1(2), :), 'LineWidth', Line_Width(1), 'MarkerSize', makesize)
hold(gca, 'on')

set(gca, 'FontSize', FontSize, 'LineWidth', kuang_width, 'FontName', FontName)
xlabel(gca, xlabel1)
ylabel(gca, ylabel1)
title(gca, 'Validation + Test Set Results')
legend(gca, legend1)
box(gca, box1)
legend(gca, le_kuang)
grid(gca, grid1)

% True vs Predicted scatter plot with regression fit
figure
fu_str4 = G_out_data.fu_str4;
rand_list4 = G_out_data.rand_list4;

data_get = [train_y_feature_label, y_train_predict];
hh(1) = scatter(data_get(:, 1), data_get(:, 2), makesize*10, 'filled', ...
    'CData', color_list(rand_list4(1), :), 'LineWidth', Line_Width(1), 'Marker', fu_str4{1, 1});
hold on;
data_get1 = [test_y_feature_label, y_test_predict];
hh(2) = scatter(data_get1(:, 1), data_get1(:, 2), makesize*10, 'filled', ...
    'CData', color_list(rand_list4(2), :), 'LineWidth', Line_Width(1), 'Marker', fu_str4{1, 2});
hold on;

lm1 = fitlm(train_y_feature_label, y_train_predict);
[y_pred1, y_ci1] = predict(lm1, train_y_feature_label);
R2_train = 1 - sum((train_y_feature_label - y_train_predict).^2) / ...
    sum((train_y_feature_label - mean(train_y_feature_label)).^2);
[sorted_x, sortIdx] = sort(train_y_feature_label);

h1(1) = fill(gca, [train_y_feature_label(sortIdx)', fliplr(train_y_feature_label(sortIdx)')], ...
    [y_ci1(sortIdx, 1)', fliplr(y_ci1(sortIdx, 2)')], color_list(rand_list4(1), :), ...
    'EdgeColor', [1, 1, 1], 'FaceAlpha', 0.3);
hold on
h2(1) = plot(train_y_feature_label, y_pred1, 'Color', color_list(rand_list4(1), :));
hold on

lm2 = fitlm(test_y_feature_label, y_test_predict);
R2_test = 1 - sum((test_y_feature_label - y_test_predict).^2) / ...
    sum((test_y_feature_label - mean(test_y_feature_label)).^2);
[y_pred2, y_ci2] = predict(lm2, test_y_feature_label);
[sorted_x1, sortIdx1] = sort(test_y_feature_label);
h1(2) = fill(gca, [test_y_feature_label(sortIdx1)', fliplr(test_y_feature_label(sortIdx1)')], ...
    [y_ci2(sortIdx1, 1)', fliplr(y_ci2(sortIdx1, 2)')], color_list(rand_list4(2), :), ...
    'EdgeColor', [1, 1, 1], 'FaceAlpha', 0.3);
hold on
h2(2) = plot(test_y_feature_label, y_pred2, 'Color', color_list(rand_list4(2), :));
hold on

txt_set = [newline 'Train: R^2 = ', num2str(R2_train) ...
    newline 'Test: R^2 = ', num2str(R2_test)];

text(min(train_y_feature_label) + 0.05 * (max(train_y_feature_label) - min(train_y_feature_label)), ...
    max(y_train_predict) - 0.1 * (max(y_train_predict) - min(y_train_predict)), ...
    txt_set, 'color', 'k', 'FontName', 'Times New Roman', 'FontSize', 11)
xlabel('True Value')
ylabel('Predicted Value')
set(gca, 'FontName', 'Times New Roman', 'FontSize', 12)

for i = 1:2
    Phdl1(i) = PlotDensHist1(hh(i));
    hold on
    Phdl1(i).plotDensHist1();
    hold on
end

legend([hh, h1, h2], {'Train True', 'Test True', 'Train 95% Conf. Bounds', ...
    'Test 95% Conf. Bounds', 'Train Regression Fit', 'Test Regression Fit'}, ...
    'EdgeColor', [0.8, 0.8, 0.8], 'FontSize', 11, 'FontName', 'Times New Roman', 'Location', 'southeast');

%% ====================== Probabilistic Interval Prediction ===============
% Kernel Density Estimation (KDE) for uncertainty quantification
% As per paper Section 5.4
beta = G_out_data.beta;
eta = G_out_data.eta;
cluster_num = G_out_data.cluster_num;

[gai_Cluster, gai_center] = kmeans(train_y_feature_label, cluster_num);
distane_vaild_mat = abs(repmat(gai_center, [1, length(vaild_y_feature_label)]) - ...
    repmat(vaild_y_feature_label', [cluster_num, 1]));
[~, label_vaild] = min(distane_vaild_mat);

distane_test_mat = abs(repmat(gai_center, [1, length(test_y_feature_label)]) - ...
    repmat(test_y_feature_label', [cluster_num, 1]));
[~, label_test] = min(distane_test_mat);

Upper1 = [];
Lower1 = [];

for cluster_la = 1:cluster_num
    index_cluster_vaild = find(label_vaild == cluster_la);
    index_cluster_test = find(label_test == cluster_la);
    
    disp('************KDE Interval Prediction (Paper Section 5.4)')
    
    kernel_label = 'normal';  % Gaussian kernel as per paper
    error_vaild = -(y_vaild_predict(index_cluster_vaild) - vaild_y_feature_label(index_cluster_vaild));
    figure;
    
    pd_1 = fitdist(error_vaild, 'Kernel', 'Kernel', kernel_label);
    
    h1 = histogram(error_vaild, 'Normalization', 'probability');
    hold on;
    disp(['Optimal bandwidth: ', num2str(pd_1.Bandwidth)])
    [f, xi] = ksdensity(error_vaild, 'Bandwidth', pd_1.Bandwidth, 'Kernel', kernel_label);
    cdf = cumsum(f) / sum(f);
    plot(xi, f, 'LineWidth', 1.2);
    hold on;
    grid on;
    set(gcf, 'color', 'w');
    xlabel('Error Value');
    ylabel('Probability');
    legend('Histogram', 'PDF')
    figure;
    plot(xi, cdf, 'LineWidth', 1.2);
    hold on;
    grid on;
    set(gcf, 'color', 'w');
    xlabel('Error Value');
    ylabel('Cumulative Probability')
    
    for m = 1:length(beta)
        confidence_level = beta(m);
        upper_bound_get = xi(find(cdf >= 1 - (1 - confidence_level)/2, 1, 'first'));
        lower_bound_get = xi(find(cdf >= (1 - confidence_level)/2, 1, 'first'));
        C2_upper = y_test_predict(index_cluster_test) + upper_bound_get;
        C2_lower = y_test_predict(index_cluster_test) + lower_bound_get;
        Lower1(index_cluster_test, m) = C2_lower;
        Upper1(index_cluster_test, m) = C2_upper;
        Mdl1{2, cluster_la}(:, m) = lower_bound_get;
        Mdl1{3, cluster_la}(:, m) = upper_bound_get;
    end
end

[value_result1] = interval_valuate1(Lower1, Upper1, test_y_feature_label, eta, beta);
value_lsit1 = [value_result1.PICP; value_result1.PINAW; value_result1.CWC; ...
    value_result1.MPICD; value_result1.AIS];
index1 = {'PICP', 'PINAW', 'CWC', 'MPICD', 'AIS'};
beta_str = [];

for j = 1:length(beta)
    beta_str{1, j} = num2str(beta(j));
end

value_lsit_table = array2table(value_lsit1);
value_lsit_table.Properties.VariableNames = (beta_str);
value_lsit_table.Properties.RowNames = index1;
disp(value_lsit_table)

color_list1 = G_out_data.color_list1;
plot_index = G_out_data.plot_index;

PlotProbability1(y_test_predict, test_y_feature_label, Lower1, Upper1, ...
    plot_index(1), plot_index(2), 'Sample Index', color_list1(1, :), ...
    color_list1(2, :), color_list1(3, :), 'Gaussian Interval Prediction', beta);

%% ====================== Display Optimized Hyperparameters ===============
% As per paper Table 2
disp('========================================');
disp('          Optimized Model Hyperparameters');
disp('========================================');
disp('【Random Forest (RF)】');
disp(['  Optimization Algorithm: ', method_mti]);
disp(['  Number of Trees: ', num2str(Model_RF.NumTrees)]);
disp(['  Minimum Leaf Size: 1']);
disp(' ');

disp('【MLP Neural Network】');
disp(['  Optimization Algorithm: ', method_mti]);
if isa(Model_MLP, 'RegressionNeuralNetwork')
    layerSizes = Model_MLP.LayerSizes;
    if length(layerSizes) == 1
        disp(['  Hidden Layer Structure: Single layer, Neurons = ', num2str(layerSizes)]);
    else
        disp(['  Hidden Layer Structure: ', num2str(length(layerSizes)), ...
            ' layers, Neurons = [', num2str(layerSizes), ']']);
    end
end
disp(' ');

disp('【LSTM Network】');
disp(['  Optimization Algorithm: ', method_mti]);
if isa(Model_LSTM, 'SeriesNetwork') || isa(Model_LSTM, 'DAGNetwork')
    layers = Model_LSTM.Layers;
    lstmLayers = find(arrayfun(@(l) contains(class(l), 'LSTM'), layers));
    if ~isempty(lstmLayers)
        lstmSizes = [];
        for i = 1:length(lstmLayers)
            if isprop(layers(lstmLayers(i)), 'NumHiddenUnits')
                lstmSizes = [lstmSizes, layers(lstmLayers(i)).NumHiddenUnits];
            elseif isprop(layers(lstmLayers(i)), 'HiddenUnits')
                lstmSizes = [lstmSizes, layers(lstmLayers(i)).HiddenUnits];
            end
        end
        if length(lstmSizes) == 1
            disp(['  LSTM Structure: Single layer, Hidden Units = ', num2str(lstmSizes)]);
        else
            disp(['  LSTM Structure: ', num2str(length(lstmSizes)), ...
                ' layers, Hidden Units = [', num2str(lstmSizes), ']']);
        end
    end
    
    dropoutLayers = find(arrayfun(@(l) contains(class(l), 'Dropout'), layers));
    if ~isempty(dropoutLayers)
        try
            if isprop(layers(dropoutLayers(1)), 'DropoutRate')
                dropoutRate = layers(dropoutLayers(1)).DropoutRate;
            elseif isprop(layers(dropoutLayers(1)), 'Probability')
                dropoutRate = layers(dropoutLayers(1)).Probability;
            elseif isprop(layers(dropoutLayers(1)), 'Rate')
                dropoutRate = layers(dropoutLayers(1)).Rate;
            else
                dropoutRate = 'Unknown';
            end
            disp(['  Dropout Rate: ', num2str(dropoutRate)]);
        catch
            disp('  Dropout Rate: Unable to retrieve');
        end
    end
end

if attention_label == 1
    disp(['  Attention Mechanism: Enabled, Heads = ', num2str(attention_head)]);
else
    disp('  Attention Mechanism: Disabled');
end
disp('========================================');

%% ====================== Export Prediction Results =======================
timestamp = datestr(now, 'yyyy_mm_dd_HH_MM_SS');

% Training set results table
train_table = table();
train_table.Index = (1:length(train_y_feature_label))';
train_table.True_Value = train_y_feature_label;
train_table.Predicted_Value = y_train_predict;
train_table.Absolute_Error = abs(train_y_feature_label - y_train_predict);
train_table.Relative_Error = abs((train_y_feature_label - y_train_predict) ./ train_y_feature_label) * 100;

% Validation set results table
vaild_table = table();
vaild_table.Index = (1:length(vaild_y_feature_label))';
vaild_table.True_Value = vaild_y_feature_label;
vaild_table.Predicted_Value = y_vaild_predict;
vaild_table.Absolute_Error = abs(vaild_y_feature_label - y_vaild_predict);
vaild_table.Relative_Error = abs((vaild_y_feature_label - y_vaild_predict) ./ vaild_y_feature_label) * 100;

% Test set results table
test_table = table();
test_table.Index = (1:length(test_y_feature_label))';
test_table.True_Value = test_y_feature_label;
test_table.Predicted_Value = y_test_predict;
test_table.Absolute_Error = abs(test_y_feature_label - y_test_predict);
test_table.Relative_Error = abs((test_y_feature_label - y_test_predict) ./ test_y_feature_label) * 100;

% Combined validation+test set results table
all_table = table();
all_table.Index = (1:length(test_y_feature_label1))';
all_table.Set_Type = [repmat({'Validation'}, length(vaild_y_feature_label), 1);
                      repmat({'Test'}, length(test_y_feature_label), 1)];
all_table.True_Value = test_y_feature_label1;
all_table.Predicted_Value = y_test_predict1;
all_table.Absolute_Error = abs(test_y_feature_label1 - y_test_predict1);
all_table.Relative_Error = abs((test_y_feature_label1 - y_test_predict1) ./ test_y_feature_label1) * 100;

% Save to Excel files
try
    train_filename = ['train_predict_results_', timestamp, '.xlsx'];
    vaild_filename = ['vaild_predict_results_', timestamp, '.xlsx'];
    test_filename = ['test_predict_results_', timestamp, '.xlsx'];
    all_filename = ['all_predict_results_', timestamp, '.xlsx'];
    
    writetable(train_table, train_filename, 'Sheet', 'Training Set Results');
    writetable(vaild_table, vaild_filename, 'Sheet', 'Validation Set Results');
    writetable(test_table, test_filename, 'Sheet', 'Test Set Results');
    writetable(all_table, all_filename, 'Sheet', 'Validation+Test Set Results');
    
    disp(['Training set results saved: ', train_filename]);
    disp(['Validation set results saved: ', vaild_filename]);
    disp(['Test set results saved: ', test_filename]);
    disp(['Combined results saved: ', all_filename]);
catch ME
    disp('Excel save failed, saving as CSV...');
    writetable(train_table, ['train_predict_results_', timestamp, '.csv']);
    writetable(vaild_table, ['vaild_predict_results_', timestamp, '.csv']);
    writetable(test_table, ['test_predict_results_', timestamp, '.csv']);
    writetable(all_table, ['all_predict_results_', timestamp, '.csv']);
    disp('Saved as CSV format');
end

% Save as MAT file
mat_filename = ['predict_results_', timestamp, '.mat'];
save(mat_filename, 'train_table', 'vaild_table', 'test_table', 'all_table', ...
    'train_y_feature_label', 'y_train_predict', ...
    'vaild_y_feature_label', 'y_vaild_predict', ...
    'test_y_feature_label', 'y_test_predict');
disp(['MAT file saved: ', mat_filename]);

%% ====================== Q-Learning Clustering Visualization =============
% As per paper Section 4.3.1 and Table 3
if exist('stacking_method_label', 'var') && strcmp(stacking_method_label, 'QLearning-动态加权')
    
    if exist('Model_Data', 'var') && isstruct(Model_Data) && isfield(Model_Data, 'Cluster_Center')
        
        Cluster_Center = Model_Data.Cluster_Center;
        numClusters = size(Cluster_Center, 1);
        
        if exist('Model_weight', 'var')
            W_best = Model_weight;
        else
            W_best = [];
        end
        
        % 3D clustering scatter plot
        figure('Name', '3D Clustering Visualization', 'Position', [100, 100, 900, 650]);
        hold on;
        
        cluster_colors = [
            0.85 0.33 0.10;   % Orange-red - Cluster 1
            0.30 0.60 0.80;   % Sky blue - Cluster 2
            0.47 0.67 0.19;   % Grass green - Cluster 3
            0.80 0.47 0.65;   % Pink-purple - Cluster 4
        ];
        
        cluster_markers = {'o', 's', '^', 'd'};
        
        if exist('y_stacking_vaild_norm', 'var') && exist('idxTrain', 'var')
            data_to_plot = y_stacking_vaild_norm;
            idxLabels = idxTrain;
            data_label = 'Validation Set';
        elseif exist('y_stacking_train_norm', 'var') && exist('idxTrain', 'var')
            data_to_plot = y_stacking_train_norm;
            idxLabels = idxTrain;
            data_label = 'Training Set';
        elseif exist('y_stacking_vaild_norm', 'var')
            data_to_plot = y_stacking_vaild_norm;
            idxLabels = knnsearch(Cluster_Center, data_to_plot);
            data_label = 'Validation Set (Assigned)';
        else
            data_to_plot = [];
            idxLabels = [];
            data_label = '';
        end
        
        if ~isempty(data_to_plot) && ~isempty(idxLabels)
            for k = 1:numClusters
                idxk = (idxLabels == k);
                if sum(idxk) > 0
                    scatter3(data_to_plot(idxk, 1), data_to_plot(idxk, 2), data_to_plot(idxk, 3), ...
                        40, 'Marker', cluster_markers{mod(k-1, length(cluster_markers))+1}, ...
                        'MarkerEdgeColor', cluster_colors(mod(k-1, size(cluster_colors, 1))+1, :), ...
                        'MarkerFaceColor', cluster_colors(mod(k-1, size(cluster_colors, 1))+1, :), ...
                        'MarkerFaceAlpha', 0.6, ...
                        'DisplayName', sprintf('Cluster %d (%d samples)', k, sum(idxk)));
                    hold on;
                end
            end
        end
        
        scatter3(Cluster_Center(:, 1), Cluster_Center(:, 2), Cluster_Center(:, 3), ...
            400, 'k', 'p', 'filled', 'LineWidth', 2, 'DisplayName', 'Cluster Centers');
        
        for k = 1:numClusters
            center_x = Cluster_Center(k, 1);
            center_y = Cluster_Center(k, 2);
            center_z = Cluster_Center(k, 3);
            
            if ~isempty(data_to_plot) && ~isempty(idxLabels)
                idxk = (idxLabels == k);
                nearby_points = data_to_plot(idxk, :);
                
                if size(nearby_points, 1) > 0
                    mean_offset_x = mean(nearby_points(:, 1)) - center_x;
                    mean_offset_y = mean(nearby_points(:, 2)) - center_y;
                    mean_offset_z = mean(nearby_points(:, 3)) - center_z;
                    
                    offset_x = -sign(mean_offset_x) * 0.08;
                    offset_y = -sign(mean_offset_y) * 0.08;
                    offset_z = -sign(mean_offset_z) * 0.10;
                else
                    offset_x = 0.08;
                    offset_y = 0.08;
                    offset_z = 0.10;
                end
            else
                offset_x = 0.08;
                offset_y = 0.08;
                offset_z = 0.10;
            end
            
            text(center_x + offset_x, center_y + offset_y, center_z + offset_z, ...
                sprintf('  C%d', k), 'FontName', 'Times New Roman', ...
                'FontSize', 12, 'FontWeight', 'bold', 'Color', 'k', ...
                'BackgroundColor', [1 1 1 0.85], 'EdgeColor', [0.5 0.5 0.5], ...
                'Margin', 3, 'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle');
        end
        
        grid on;
        box on;
        view(45, 25);
        xlabel('RF Prediction', 'FontName', 'Times New Roman', 'FontSize', 13);
        ylabel('MLP Prediction', 'FontName', 'Times New Roman', 'FontSize', 13);
        zlabel('LSTM Prediction', 'FontName', 'Times New Roman', 'FontSize', 13);
        title(sprintf('Q-Learning Clustering Results (%s)', data_label), ...
            'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
        legend('Location', 'best', 'FontName', 'Times New Roman', 'FontSize', 10);
        set(gca, 'FontName', 'Times New Roman', 'FontSize', 11, 'LineWidth', 1.2);
        
        % Weight distribution bar chart
        if ~isempty(W_best)
            figure('Name', 'Optimal Weight Distribution', 'Position', [100, 100, 650, 500]);
            
            bar_width = 0.25;
            x_pos = 1:numClusters;
            hold on;
            b1 = bar(x_pos - bar_width, W_best(:, 1), bar_width, ...
                'FaceColor', cluster_colors(1, :), 'EdgeColor', 'k', 'LineWidth', 0.8);
            b2 = bar(x_pos, W_best(:, 2), bar_width, ...
                'FaceColor', cluster_colors(2, :), 'EdgeColor', 'k', 'LineWidth', 0.8);
            b3 = bar(x_pos + bar_width, W_best(:, 3), bar_width, ...
                'FaceColor', cluster_colors(3, :), 'EdgeColor', 'k', 'LineWidth', 0.8);
            
            for i = 1:numClusters
                text(x_pos(i) - bar_width, W_best(i, 1) + 0.02, sprintf('%.3f', W_best(i, 1)), ...
                    'HorizontalAlignment', 'center', 'FontSize', 9);
                text(x_pos(i), W_best(i, 2) + 0.02, sprintf('%.3f', W_best(i, 2)), ...
                    'HorizontalAlignment', 'center', 'FontSize', 9);
                text(x_pos(i) + bar_width, W_best(i, 3) + 0.02, sprintf('%.3f', W_best(i, 3)), ...
                    'HorizontalAlignment', 'center', 'FontSize', 9);
            end
            
            set(gca, 'XTick', x_pos, 'XTickLabel', arrayfun(@(x) sprintf('Cluster %d', x), 1:numClusters, 'UniformOutput', false));
            xlabel('Cluster ID', 'FontName', 'Times New Roman', 'FontSize', 13);
            ylabel('Weight Value', 'FontName', 'Times New Roman', 'FontSize', 13);
            title('Optimal Weight Combination for Each Cluster', 'FontName', 'Times New Roman', 'FontSize', 14, 'FontWeight', 'bold');
            legend({'RF Weight', 'MLP Weight', 'LSTM Weight'}, 'Location', 'best', 'FontName', 'Times New Roman');
            grid on;
            set(gca, 'FontName', 'Times New Roman', 'FontSize', 11, 'LineWidth', 1.2);
            ylim([0, 1]);
        end
        
        % Export clustering data
        center_table = table();
        center_table.Cluster_ID = (1:numClusters)';
        center_table.RF_Center = Cluster_Center(:, 1);
        center_table.MLP_Center = Cluster_Center(:, 2);
        center_table.LSTM_Center = Cluster_Center(:, 3);
        
        if ~isempty(W_best)
            center_table.RF_Weight = W_best(:, 1);
            center_table.MLP_Weight = W_best(:, 2);
            center_table.LSTM_Weight = W_best(:, 3);
        end
        
        stats_table = table();
        stats_table.Cluster_ID = (1:numClusters)';
        if exist('idxTrain', 'var')
            cluster_counts = histcounts(idxTrain, 1:numClusters+1);
            stats_table.Sample_Count = cluster_counts';
            stats_table.Percentage = (cluster_counts' / sum(cluster_counts)) * 100;
        else
            stats_table.Sample_Count = zeros(numClusters, 1);
            stats_table.Percentage = zeros(numClusters, 1);
        end
        
        cluster_filename = ['ql_clustering_results_', timestamp, '.xlsx'];
        writetable(center_table, cluster_filename, 'Sheet', 'Cluster Centers and Weights');
        writetable(stats_table, cluster_filename, 'Sheet', 'Cluster Statistics');
        
        disp('----------------------------------------');
        disp('Cluster Centers and Optimal Weights:');
        disp(center_table);
        disp('----------------------------------------');
        disp('Cluster Statistics:');
        disp(stats_table);
        disp('----------------------------------------');
        disp(['Clustering data exported to: ', cluster_filename]);
    end
end

disp('========================================');
disp('All analysis completed successfully!');
disp('========================================');