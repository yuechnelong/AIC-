function [Model_weight,y_train_predict_norm,y_vaild_predict_norm,y_test_predict_norm,Model_Data]=stacking_method(y_stacking_train_norm,y_stacking_vaild_norm,y_stacking_test_norm,vaild_y_feature_label_norm,stacking_method_label,base_model_label,numStates,MaxEpisodes)
   
Model_Data=[];
Model_weight=[];
if strcmp(stacking_method_label,'Average Weighting')==1
    % Average weighting ensemble
    combined_weight=ones(1,size(y_stacking_vaild_norm,2))*1./size(y_stacking_vaild_norm,2);

    y_train_predict_norm=sum(y_stacking_train_norm.*combined_weight,2);
    y_vaild_predict_norm=sum(y_stacking_vaild_norm.*combined_weight,2);
    y_test_predict_norm=sum(y_stacking_test_norm.*combined_weight,2);    

    Model_weight=combined_weight;

    w = Model_weight(:);                          % Convert to column vector
    lab = string(base_model_label(:));            % Convert to string column

    T = table(lab, w, 'VariableNames', {'Model', 'Weight'});

    T = sortrows(T, 'Weight', 'descend');

    disp('=== Model Ensemble Weights (sorted) ===')
    disp(T)

    color=[0.717647058823529,0.682352941176471,0.741176470588235;...
        0.807843137254902,0.792156862745098,0.890196078431373;0.580392156862745,...
        0.525490196078431,0.729411764705882;0.392156862745098,0.345098039215686,...
        0.470588235294118;0.560784313725490,0.533333333333333,0.741176470588235;...
        0.372549019607843,0.282352941176471,0.600000000000000;0.0156862745098039,...
        0.0196078431372549,0.0156862745098039];% Color data

figure('Units', 'pixels', ...
    'Position', [100 100 450 275]);

y = combined_weight;     % Y-axis for bar chart
width = 0.7;              % Bar width 0~1

for i = 1:length(y)
    b = bar(i, y(i), width);
    set(b, ...
        'FaceColor', color(i,:), ...
        'EdgeColor', color(i+3,:), ...
        'LineWidth', 1.5);
    hold on

    % ====== Add value labels (4 decimal places) ======
    text(i, y(i), sprintf('%.4f', y(i)), ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom', ...
        'FontSize', 10, ...
        'FontName', 'Times New Roman');
end

ylabel('Weight')
xticks(1:length(y));
xticklabels(base_model_label)

box off
set(gca, "FontSize", 12, ...
         "LineWidth", 1.5, ...
         "FontName", "Times New Roman")

elseif strcmp(stacking_method_label,'MAE-Softmax Weighting')==1
    % Softmax weighting based on validation set MAE
    MAE  = zeros(1,size(y_stacking_vaild_norm,2));

    for i = 1:size(y_stacking_vaild_norm,2)
        y_pred = y_stacking_vaild_norm(:,i);
        y_true = vaild_y_feature_label_norm;

        % MAE
        MAE(i) = mean(abs(y_true - y_pred));
    end

    beta = 5;

    MAE_shift = MAE - min(MAE);  % Prevent exponential explosion
    weight = exp(-beta * MAE_shift);
    combined_weight = weight / sum(weight);

    y_train_predict_norm=sum(y_stacking_train_norm.*combined_weight,2);
    y_vaild_predict_norm=sum(y_stacking_vaild_norm.*combined_weight,2);
    y_test_predict_norm=sum(y_stacking_test_norm.*combined_weight,2);    
    Model_weight=combined_weight;   

   w = Model_weight(:);                          % Convert to column vector
    lab = string(base_model_label(:));            % Convert to string column

    T = table(lab, w, 'VariableNames', {'Model', 'Weight'});

    T = sortrows(T, 'Weight', 'descend');

    disp('=== Model Ensemble Weights (sorted) ===')
    disp(T)

    color=[0.717647058823529,0.682352941176471,0.741176470588235;...
        0.807843137254902,0.792156862745098,0.890196078431373;0.580392156862745,...
        0.525490196078431,0.729411764705882;0.392156862745098,0.345098039215686,...
        0.470588235294118;0.560784313725490,0.533333333333333,0.741176470588235;...
        0.372549019607843,0.282352941176471,0.600000000000000;0.0156862745098039,...
        0.0196078431372549,0.0156862745098039];% Color data

    figure('Units', 'pixels', ...
        'Position', [100 100 450 275]);

    y = combined_weight;     % Y-axis for bar chart
    width = 0.7;              % Bar width 0~1

    for i = 1:length(y)
        b = bar(i, y(i), width);
        set(b, ...
            'FaceColor', color(i,:), ...
            'EdgeColor', color(i+3,:), ...
            'LineWidth', 1.5);
        hold on

        % ====== Add value labels (4 decimal places) ======
        text(i, y(i), sprintf('%.4f', y(i)), ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', ...
            'FontSize', 10, ...
            'FontName', 'Times New Roman');
    end

    ylabel('Weight')
    xticks(1:length(y));
    xticklabels(base_model_label)

    box off
    set(gca, "FontSize", 12, ...
        "LineWidth", 1.5, ...
        "FontName", "Times New Roman")

elseif strcmp(stacking_method_label,'RMSE-Softmax Weighting')==1
    % Softmax weighting based on validation set RMSE
    RMSE  = zeros(1,size(y_stacking_vaild_norm,2));

    for i = 1:size(y_stacking_vaild_norm,2)
        y_pred = y_stacking_vaild_norm(:,i);
        y_true = vaild_y_feature_label_norm;
        %
        RMSE(i) = sqrt(mean((y_true - y_pred).^2));
    end

    beta = 5;

    RMSE_shift = RMSE - min(RMSE);  % Prevent exponential explosion
    weight = exp(-beta * RMSE_shift);
    combined_weight = weight / sum(weight);

    y_train_predict_norm=sum(y_stacking_train_norm.*combined_weight,2);
    y_vaild_predict_norm=sum(y_stacking_vaild_norm.*combined_weight,2);
    y_test_predict_norm=sum(y_stacking_test_norm.*combined_weight,2);    
    Model_weight=combined_weight;   

   w = Model_weight(:);                          % Convert to column vector
    lab = string(base_model_label(:));            % Convert to string column

    T = table(lab, w, 'VariableNames', {'Model', 'Weight'});

    T = sortrows(T, 'Weight', 'descend');

    disp('=== Model Ensemble Weights (sorted) ===')
    disp(T)

    color=[0.717647058823529,0.682352941176471,0.741176470588235;...
        0.807843137254902,0.792156862745098,0.890196078431373;0.580392156862745,...
        0.525490196078431,0.729411764705882;0.392156862745098,0.345098039215686,...
        0.470588235294118;0.560784313725490,0.533333333333333,0.741176470588235;...
        0.372549019607843,0.282352941176471,0.600000000000000;0.0156862745098039,...
        0.0196078431372549,0.0156862745098039];% Color data

    figure('Units', 'pixels', ...
        'Position', [100 100 450 275]);

    y = combined_weight;     % Y-axis for bar chart
    width = 0.7;              % Bar width 0~1

    for i = 1:length(y)
        b = bar(i, y(i), width);
        set(b, ...
            'FaceColor', color(i,:), ...
            'EdgeColor', color(i+3,:), ...
            'LineWidth', 1.5);
        hold on

        % ====== Add value labels (4 decimal places) ======
        text(i, y(i), sprintf('%.4f', y(i)), ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', ...
            'FontSize', 10, ...
            'FontName', 'Times New Roman');
    end

    ylabel('Weight')
    xticks(1:length(y));
    xticklabels(base_model_label)

    box off
    set(gca, "FontSize", 12, ...
        "LineWidth", 1.5, ...
        "FontName", "Times New Roman")
%%
elseif strcmp(stacking_method_label,'MAE-R2-Softmax Weighting')==1
    
    MAE_R2  = zeros(1,size(y_stacking_vaild_norm,2));

    for i = 1:size(y_stacking_vaild_norm,2)
        y_pred = y_stacking_vaild_norm(:,i);
        y_true = vaild_y_feature_label_norm;

        MAE(i) = mean(abs(y_true - y_pred));
        SS_res = sum((y_true - y_pred).^2);
        SS_tot = sum((y_true - mean(y_true)).^2);
        R2(i)  = 1 - SS_res / SS_tot;       
        %
        MAE_R2(i) = MAE(i)/R2(i);
    end

    beta = 5;

    MAE_R2_shift = MAE_R2 - min(MAE_R2);  % Prevent exponential explosion
    weight = exp(-beta * MAE_R2_shift);
    combined_weight = weight / sum(weight);

    y_train_predict_norm=sum(y_stacking_train_norm.*combined_weight,2);
    y_vaild_predict_norm=sum(y_stacking_vaild_norm.*combined_weight,2);
    y_test_predict_norm=sum(y_stacking_test_norm.*combined_weight,2);    
    Model_weight=combined_weight;   

   w = Model_weight(:);                          % Convert to column vector
    lab = string(base_model_label(:));            % Convert to string column

    T = table(lab, w, 'VariableNames', {'Model', 'Weight'});

    T = sortrows(T, 'Weight', 'descend');

    disp('=== Model Ensemble Weights (sorted) ===')
    disp(T)

    color=[0.717647058823529,0.682352941176471,0.741176470588235;...
        0.807843137254902,0.792156862745098,0.890196078431373;0.580392156862745,...
        0.525490196078431,0.729411764705882;0.392156862745098,0.345098039215686,...
        0.470588235294118;0.560784313725490,0.533333333333333,0.741176470588235;...
        0.372549019607843,0.282352941176471,0.600000000000000;0.0156862745098039,...
        0.0196078431372549,0.0156862745098039];% Color data

    figure('Units', 'pixels', ...
        'Position', [100 100 450 275]);

    y = combined_weight;     % Y-axis for bar chart
    width = 0.7;              % Bar width 0~1

    for i = 1:length(y)
        b = bar(i, y(i), width);
        set(b, ...
            'FaceColor', color(i,:), ...
            'EdgeColor', color(i+3,:), ...
            'LineWidth', 1.5);
        hold on

        % ====== Add value labels (4 decimal places) ======
        text(i, y(i), sprintf('%.4f', y(i)), ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', ...
            'FontSize', 10, ...
            'FontName', 'Times New Roman');
    end

    ylabel('Weight')
    xticks(1:length(y));
    xticklabels(base_model_label)

    box off
    set(gca, "FontSize", 12, ...
        "LineWidth", 1.5, ...
        "FontName", "Times New Roman")

elseif strcmp(stacking_method_label,'Linear Regression')==1

    X=ones(size(y_stacking_vaild_norm,1),1);
    stacking_x_feature_label_norm1=[X,y_stacking_vaild_norm];
    alpha1=0.05;% Confidence interval

    [b,bint,r,rint,stats] = regress(vaild_y_feature_label_norm,stacking_x_feature_label_norm1,alpha1);
    
    y_train_predict_norm=b(1)+y_stacking_train_norm*b(2:end);  % Training set predictions
    y_vaild_predict_norm=b(1)+y_stacking_vaild_norm*b(2:end);  % Validation set predictions
    y_test_predict_norm=b(1)+y_stacking_test_norm*b(2:end);  % Test set predictions

    Model_Data{1,1}=b(2:end);
    Model_Data{1,2}=b(1);

    eqn = sprintf('y = %.4f', b(1));   % Constant term with 4 decimal places
    for i = 1:length(base_model_label)
        if b(i+1) >= 0
            eqn = sprintf('%s + %.4f*%s', eqn, b(i+1), base_model_label{i});
        else
            eqn = sprintf('%s - %.4f*%s', eqn, abs(b(i+1)), base_model_label{i});
        end
    end
    disp('Standardized Stacking Regression Equation********************')
    disp(eqn)
  elseif strcmp(stacking_method_label,'LASSO Regression')==1

      [B,FitInfo] = lasso(y_stacking_vaild_norm,vaild_y_feature_label_norm,'Alpha',1);
      coef = B(:,1); coef0 = FitInfo.Intercept(1);% Constant coefficient
      Model_Data{1,1}=coef;
      Model_Data{1,2}=coef0;
      y_train_predict_norm=coef0+y_stacking_train_norm*coef;  % Training set predictions
      y_vaild_predict_norm=coef0+y_stacking_vaild_norm*coef;  % Validation set predictions
      y_test_predict_norm=coef0+y_stacking_test_norm*coef;  % Test set predictions
      b=[coef0;coef];

      data_biao2=base_model_label;

      eqn = sprintf('y = %.4f', b(1));   % Constant term with 4 decimal places
      % Iterate through each feature to build the equation
      for i = 1:length(data_biao2)
          if b(i+1) >= 0
              eqn = sprintf('%s + %.4f*%s', eqn, b(i+1), data_biao2{i});
          else
              eqn = sprintf('%s - %.4f*%s', eqn, abs(b(i+1)), data_biao2{i});
          end
      end
      disp('Standardized Regression Equation********************')
      disp(eqn)

elseif strcmp(stacking_method_label,'Symbolic Regression')==1
 
 data_biao2= base_model_label;

 [vaild_x_feature_label_norm_SR, Xoutvars,masklist] = generate_SR(y_stacking_vaild_norm, data_biao2);

 [train_x_feature_label_norm_SR] = generate_SR_Pre(y_stacking_train_norm, data_biao2,masklist);

 [test_x_feature_label_norm_SR] = generate_SR_Pre(y_stacking_test_norm, data_biao2,masklist);

max_fun=3; % Set maximum polynomial terms

cor_ref=corr(vaild_x_feature_label_norm_SR,vaild_y_feature_label_norm);  % Calculate the most correlated features

[~,index_sort_cor]=sort(abs(cor_ref),'descend');

train_x_feature_label_norm_SR1=train_x_feature_label_norm_SR(:,index_sort_cor(1:max_fun));

vaild_x_feature_label_norm_SR1=vaild_x_feature_label_norm_SR(:,index_sort_cor(1:max_fun));

test_x_feature_label_norm_SR1=test_x_feature_label_norm_SR(:,index_sort_cor(1:max_fun));

Xoutvars1=Xoutvars(index_sort_cor);

X=ones(size(vaild_x_feature_label_norm_SR1,1),1);

vaild_x_feature_label_norm_SR2=[X,vaild_x_feature_label_norm_SR1];

[b,bint,r,rint,stats] = regress(vaild_y_feature_label_norm,vaild_x_feature_label_norm_SR2);

eqn = sprintf('y = %.4f', b(1));   % Constant term with 4 decimal places
% Iterate through each feature to build the equation
for i = 1:length(b)-1
    if b(i+1) >= 0
        eqn = sprintf('%s + %.4f*%s', eqn, b(i+1), Xoutvars1{(i)});
    else
        eqn = sprintf('%s - %.4f*%s', eqn, abs(b(i+1)), Xoutvars1{(i)});
    end
end
disp('Standardized Symbolic Stacking Equation********************')
disp(eqn)

y_train_predict_norm=b(1)+train_x_feature_label_norm_SR1*b(2:end);
y_vaild_predict_norm=b(1)+vaild_x_feature_label_norm_SR1*b(2:end); 
y_test_predict_norm=b(1)+test_x_feature_label_norm_SR1*b(2:end);

Model_Data{2,1}=b(2:end); Model_Data{2,2}=b(1);  Model_Data{2,3}=masklist; Model_Data{2,4}=index_sort_cor(1:max_fun); Model_Data{2,5}=Xoutvars1;

elseif strcmp(stacking_method_label,'GAM Regression')==1
    Mdl=   fitrgam(y_stacking_vaild_norm,vaild_y_feature_label_norm);
    y_train_predict_norm=predict(Mdl,y_stacking_train_norm);  % Training set predictions
    y_vaild_predict_norm=predict(Mdl,y_stacking_vaild_norm);  % Validation set predictions
    y_test_predict_norm=predict(Mdl,y_stacking_test_norm);  % Test set predictions

    Model_Data=Mdl;

elseif strcmp(stacking_method_label,'BP Neural Network')==1
    hidden_size=[3];
    Mdl=fitrnet(y_stacking_vaild_norm,vaild_y_feature_label_norm,"LayerSizes",hidden_size,"Lambda",0.2); % Neurons and activation function
    Model_Data=Mdl;
    y_train_predict_norm=predict(Mdl,y_stacking_train_norm);  % Training set predictions
    y_vaild_predict_norm=predict(Mdl,y_stacking_vaild_norm);  % Validation set predictions
    y_test_predict_norm=predict(Mdl,y_stacking_test_norm);  % Test set predictions

elseif strcmp(stacking_method_label,'SVM')==1
    Mdl=   fitrsvm(y_stacking_vaild_norm,vaild_y_feature_label_norm);
    y_train_predict_norm=predict(Mdl,y_stacking_train_norm);  % Training set predictions
    y_vaild_predict_norm=predict(Mdl,y_stacking_vaild_norm);  % Validation set predictions
    y_test_predict_norm=predict(Mdl,y_stacking_test_norm);  % Test set predictions

    Model_Data=Mdl;

elseif strcmp(stacking_method_label,'Random Forest')==1
    Mdl=   TreeBagger(10,y_stacking_vaild_norm,vaild_y_feature_label_norm,'Method','regression');
    y_train_predict_norm=predict(Mdl,y_stacking_train_norm);  % Training set predictions
    y_vaild_predict_norm=predict(Mdl,y_stacking_vaild_norm);  % Validation set predictions
    y_test_predict_norm=predict(Mdl,y_stacking_test_norm);  % Test set predictions
    Model_Data=Mdl;

elseif strcmp(stacking_method_label,'Q-Learning Dynamic Weighting')==1
    
    % numStates=5; % Number of clusters for prediction data
    % MaxEpisodes=50; % Maximum training episodes

    [W_best,Cluster_Center,trainOpts,trainingStats]=QLnearning_train(y_stacking_vaild_norm,vaild_y_feature_label_norm,numStates,MaxEpisodes);
    Model_Data.Cluster_Center=Cluster_Center;
    Model_Data.trainOpts=trainOpts;
    Model_weight=W_best;

     [y_train_predict_norm,~]=QLnearning_predict(y_stacking_train_norm,W_best,Cluster_Center);

     [y_vaild_predict_norm,~]=QLnearning_predict(y_stacking_vaild_norm,W_best,Cluster_Center);
   
     [y_test_predict_norm,WUsed]=QLnearning_predict(y_stacking_test_norm,W_best,Cluster_Center);

%%
x = 1:size(WUsed,1);
figure('Color','w','Position',[200 200 550 330]);
h = area(x, WUsed, 'LineStyle','none');
hold on;
% Color scheme
h(1).FaceColor = [0.33 0.56 0.78];
h(2).FaceColor = [0.90 0.62 0.29];
h(3).FaceColor = [0.57 0.69 0.56];
% Transparency
h(1).FaceAlpha = 0.6;
h(2).FaceAlpha = 0.6;
h(3).FaceAlpha = 0.6;

% Cumulative boundary lines
cumW = cumsum(WUsed,2);
plot(x, cumW(:,1), 'w-', 'LineWidth',0.8);
plot(x, cumW(:,2), 'w-', 'LineWidth',0.8);
plot(x, cumW(:,3), 'w-', 'LineWidth',0.8);
grid on;
box on;
xlim([1 size(WUsed,1)]);
ylim([0 1]);
xlabel('Sample Index','FontName','Times New Roman','FontSize',12);
ylabel('Weight Proportion','FontName','Times New Roman','FontSize',12);
title('Dynamic Weight Allocation on the Test Set','FontName','Times New Roman','FontSize',12);
legend(base_model_label, ...
    'Location','best', ...
    'FontName','Times New Roman', ...
    'FontSize',11);
set(gca,'FontSize',12,'FontName','Times New Roman','LineWidth',1.2);
%%
ep = trainingStats.EpisodeIndex;
reward = trainingStats.EpisodeReward;
avgReward = trainingStats.AverageReward;

reward_smooth = movmean(reward,3);   % 3-point moving average, can be adjusted

figure('Color','w','Position',[200 200 660 400]);

plot(ep, reward, '--o', 'LineWidth',1.0, 'MarkerSize',4); hold on;
plot(ep, reward_smooth, '-', 'LineWidth',2.0);
plot(ep, avgReward, '-s', 'LineWidth',1.8, 'MarkerSize',5);

grid on;
box on;
xlabel('Episode','FontName','Times New Roman','FontSize',12);
ylabel('Reward','FontName','Times New Roman','FontSize',12);
title('Q-Learning Training Reward Curve','FontName','Times New Roman','FontSize',12);
legend({'Episode Reward','Smoothed Reward','Average Reward'}, ...
    'Location','best', ...
    'FontName','Times New Roman','FontSize',11);

set(gca,'FontName','Times New Roman','FontSize',12,'LineWidth',1.2);
end

end


%%
function [W_best,Cluster_Center,trainOpts,trainingStats]=QLnearning_train(y_stacking_vaild_norm,vaild_y_feature_label_norm,numStates,MaxEpisodes)
% ===================== State Discretization =====================
% Use k-means clustering on training set to map samples to discrete states
[idxTrain, Cluster_Center] = kmeans(y_stacking_vaild_norm, numStates, ...
    "Replicates", 10, "Distance", "sqeuclidean");
figure('Color','w','Position',[200 150 690 560]);
hold on;

% -------- Preset colors (modifiable) --------
cluster_colors = [
    0.30 0.51 0.74
    0.87 0.56 0.29
    0.56 0.73 0.56
    0.75 0.47 0.67
    0.55 0.63 0.80
    0.85 0.37 0.37
    0.40 0.76 0.65
    0.93 0.76 0.30
];
% -------- Preset marker symbols --------
cluster_markers = {'o','s','^','d','v','>','<','p','o','s','^','d','v','>','<','p'};

numClusters = numStates;

for k = 1:numClusters
    idxk = (idxTrain == k);

    scatter3(y_stacking_vaild_norm(idxk,1), y_stacking_vaild_norm(idxk,2), y_stacking_vaild_norm(idxk,3), ...
        20, ...
        'Marker', cluster_markers{mod(k-1,length(cluster_markers))+1}, ...
        'MarkerEdgeColor', cluster_colors(mod(k-1,size(cluster_colors,1))+1,:), ...
        'MarkerFaceColor', cluster_colors(mod(k-1,size(cluster_colors,1))+1,:), ...
        'LineWidth', 0.8);
end

% -------- Plot cluster centers --------
scatter3(Cluster_Center(:,1), Cluster_Center(:,2), Cluster_Center(:,3), ...
    180, 'kp', 'filled', 'LineWidth', 1.5);

% -------- Add labels to cluster centers --------
for k = 1:numClusters
    text(Cluster_Center(k,1), Cluster_Center(k,2), Cluster_Center(k,3), ...
        ['  C' num2str(k)], ...
        'FontName','Times New Roman', ...
        'FontSize',11, ...
        'FontWeight','bold', ...
        'Color','k');
end

grid on;
box on;
view(45,25);

xlabel('Model 1 Prediction','FontName','Times New Roman','FontSize',12);
ylabel('Model 2 Prediction','FontName','Times New Roman','FontSize',12);
zlabel('Model 3 Prediction','FontName','Times New Roman','FontSize',12);
title('Sample Clustering Results', ...
    'FontName','Times New Roman','FontSize',12);

legendEntries = cell(numClusters+1,1);
for k = 1:numClusters
    legendEntries{k} = ['Cluster ' num2str(k)];
end
legendEntries{end} = 'Cluster Centers';

legend(legendEntries, ...
    'Location','eastoutside', ...
    'FontName','Times New Roman', ...
    'FontSize',11);

set(gca,'FontName','Times New Roman','FontSize',12,'LineWidth',1.2);

nTrain=size(y_stacking_vaild_norm,1);
%% ===================== Candidate Actions (Candidate Weight Set) =====================
Wset = ones(1,size(y_stacking_vaild_norm,2)).*1/size(y_stacking_vaild_norm,2);

for i = 1:size(y_stacking_vaild_norm,2)
    y_pred = y_stacking_vaild_norm(:,i);
    y_true = vaild_y_feature_label_norm;

    MAE(i) = mean(abs(y_true - y_pred));
    SS_res = sum((y_true - y_pred).^2);
    SS_tot = sum((y_true - mean(y_true)).^2);
    R2(i)  = 1 - SS_res / SS_tot; 
    RMSE(i) = sqrt(mean((y_true - y_pred).^2));
    %
    MAE_R2(i) = MAE(i)/R2(i);
end

beta = 5;
MAE_R2_shift = MAE_R2 - min(MAE_R2);  % Prevent exponential explosion
weight = exp(-beta * MAE_R2_shift);
combined_weight_MAE_R2 = weight / sum(weight);

RMSE_shift = RMSE - min(RMSE);  % Prevent exponential explosion
weight = exp(-beta * RMSE_shift);
combined_weight_RMSE = weight / sum(weight);

MAE_shift = MAE - min(MAE);  % Prevent exponential explosion
weight = exp(-beta * MAE_shift);
combined_weight_MAE = weight / sum(weight);

for N=1:3
    if N==1
         baseWeight = combined_weight_MAE_R2;
    elseif N==2
        baseWeight = combined_weight_RMSE;
    elseif N==3
        baseWeight = combined_weight_MAE;        
    end

    numNewWeights = 10;  % Number of newly generated weights   
    % Small range random perturbation
    perturbationRange = 0.2;  % e.g., 0.05 represents maximum perturbation range
    randomWeights = zeros(numNewWeights, length(baseWeight));  % Initialize new weight set

    for i = 1:numNewWeights
        % Add random perturbation to base weights
        perturbation = randn(1, length(baseWeight)) * perturbationRange;
        newWeight = baseWeight + perturbation;

        % Ensure weights are positive and sum to 1
        newWeight = max(newWeight, 0);  % Set negative weights to 0
        newWeight = newWeight / sum(newWeight);  % Renormalize to sum to 1
        % Store generated new weights into matrix
        randomWeights(i, :) = newWeight;
    end
    % Assume Wset is already defined as the candidate weight set
    Wset = [Wset; randomWeights];
end

step = 0.15;
for t = 0:step:1
    w1=rand(1);
    for w2 = 0:step:1-w1
        w3 = 1 - w1 - w2;
        Wset = [Wset; w1, w2, w3];
    end
end

Wset(Wset(:,end)<0,:)=[];
Wset = Wset(randperm(size(Wset,1)), :);
%%
% ===================== Create Custom Environment =====================
env = createStackingQEnv(idxTrain, y_stacking_vaild_norm, vaild_y_feature_label_norm, Wset);

% ===================== Create Q-learning Agent =====================
obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);

qTable = rlTable(obsInfo, actInfo);
qFcnAppx = rlQValueFunction(qTable, obsInfo, actInfo);

qAgent = rlQAgent(qFcnAppx);

% Agent parameters
qAgent.AgentOptions.EpsilonGreedyExploration.Epsilon = 0.08;
qAgent.AgentOptions.CriticOptimizerOptions.LearnRate = 0.05;
qAgent.AgentOptions.DiscountFactor = 0.95;

% ===================== Training Parameters =====================
trainOpts = rlTrainingOptions;
trainOpts.MaxStepsPerEpisode = round(nTrain/2);
trainOpts.MaxEpisodes = MaxEpisodes;
trainOpts.StopTrainingCriteria = "AverageReward";
trainOpts.StopTrainingValue = -0.02;
trainOpts.ScoreAveragingWindowLength = 10;
trainOpts.Verbose = true;
trainOpts.Plots = "training-progress";
disp(trainOpts)
doTraining = true;

if doTraining
    trainingStats = train(qAgent, env, trainOpts);
else
    load("stackingQAgent.mat", "qAgent");
end
% Select action with maximum Q-value for each state
critic = getCritic(qAgent);
Qmat = critic.Learnables{1, 1} ;
[~, bestActionPerState] = max(Qmat, [], 2);

disp('Optimal action index for each state:');
disp(bestActionPerState');

disp('Optimal weights for each state:');
for s = 1:numStates
    fprintf('State %d -> Action %d -> Weight = [%.3f %.3f %.3f]\n', ...
        s, bestActionPerState(s), Wset(bestActionPerState(s),1), ...
        Wset(bestActionPerState(s),2), Wset(bestActionPerState(s),3));
end
W_best=Wset(bestActionPerState,:);
end

%%
function [y_stacking,WUsed]=QLnearning_predict(y_stacking_X_test,W_best,Cluster_Center)
% Assign states to test set based on cluster centers
idxTest = knnsearch(Cluster_Center, y_stacking_X_test);
Ntest = size(y_stacking_X_test,1);
Yhat = zeros(Ntest,1);
WUsed = zeros(Ntest,size(y_stacking_X_test,2));
for i = 1:Ntest
    s = idxTest(i);                     % State of current sample
    w=W_best(s,:);
    Yhat(i) = y_stacking_X_test(i,:) * w';
    WUsed(i,:) = w;
end
y_stacking=Yhat;
end

%%
function env = createStackingQEnv(stateSeq, P, Y, Wset)
% stateSeq : N×1 discrete state sequence (values 1~S)
% P        : N×M predictions from each model
% Y        : N×1 true values
% Wset     : K×M candidate weight set
    data.stateSeq = stateSeq(:);
    data.P = P;
    data.Y = Y;
    data.Wset = Wset;

    data.N = size(P,1);
    data.S = max(stateSeq);
    data.K = size(Wset,1);
    data.M = size(P,2);

    % Finite state specification: 1~S
    obsInfo = rlFiniteSetSpec(num2cell(1:data.S));
    obsInfo.Name = "StackingState";

    % Finite action specification: 1~K
    actInfo = rlFiniteSetSpec(num2cell(1:data.K));
    actInfo.Name = "WeightAction";

    env = rlFunctionEnv(obsInfo, actInfo, ...
        @(action, loggedSignals) stackingQStepFcn(action, loggedSignals, data), ...
        @() stackingQResetFcn(data));
end
%%
function [initialObservation, loggedSignals] = stackingQResetFcn(data)

    loggedSignals.Index = 1;
    loggedSignals.Data = data;

    initialObservation = data.stateSeq(1);
end
%%
function [nextObservation, reward, isDone, loggedSignals] = stackingQStepFcn(action, loggedSignals, data)
    idx = loggedSignals.Index;
    y_true = data.Y(idx);
    p_now  = data.P(idx,:);          % 1×M
    w = data.Wset(action,:);         % 1×M
    % Stacking ensemble prediction
    y_hat = p_now * w';

    % Reward calculation
    err = (y_true - y_hat);
    reward = -abs(err);

    idx = idx + 1;
    if idx > data.N
        isDone = true;
        nextObservation = data.stateSeq(end);
    else
        isDone = false;
        nextObservation = data.stateSeq(idx);
        loggedSignals.Index = idx;
    end
end