function [y_predict_norm]=stacking_predict(Mdl,X,stacking_method_label,Model_Data)
% Mdl: Ensemble model
% X: Input features
% stacking_method_label: Ensemble strategy (e.g., RMSE-Softmax Weighting, MAE-R2-Softmax Weighting)
if strcmp(stacking_method_label,'Average Weighting')==1||strcmp(stacking_method_label,'MAE-Softmax Weighting')==1||...
        strcmp(stacking_method_label,'RMSE-Softmax Weighting')==1 || strcmp(stacking_method_label,'MAE-R2-Softmax Weighting')==1
    % Average weighting combination
    combined_weight=Mdl;
    y_predict_norm=sum(X.*combined_weight,2);

elseif strcmp(stacking_method_label,'Linear Regression')==1
    b=ones(size(X,2)+1,1);
    b(2:end)=Model_Data{1,1};
    b(1)=Model_Data{1,2};
    y_predict_norm=b(1)+X*b(2:end);

elseif strcmp(stacking_method_label,'Symbolic Regression')==1

    cof1=Model_Data{2,1};  % = b(2:end)
    cof0=Model_Data{2,2};  % = b(1)
    masklist=Model_Data{2,3}; % = masklist
    index_sort_cor1=Model_Data{2,4}; % = index_sort_cor(1:max_fun)
    n = size(X,2); 
    data_biao2 = arrayfun(@(k) sprintf('F%d', k), 1:n, 'UniformOutput', false);
    % data_biao2=[];
    [test_x_feature_label_norm_SR_pre] = generate_SR_Pre(X, data_biao2, masklist);
    test_x_feature_label_norm_SR_pre1=test_x_feature_label_norm_SR_pre(:,index_sort_cor1);
    y_predict_norm=cof0+test_x_feature_label_norm_SR_pre1*cof1;  % Test set predictions

elseif strcmp(stacking_method_label,'LASSO Regression')==1
    b=ones(size(X,2)+1,1);
    b(2:end)=Model_Data{1,1};
    b(1)=Model_Data{1,2};
    y_predict_norm=b(1)+X*b(2:end);

elseif strcmp(stacking_method_label,'GAM Regression')==1
    Mdl=Model_Data;
    y_predict_norm=predict(Mdl,X);

elseif strcmp(stacking_method_label,'BP Neural Network')==1
    Mdl=Model_Data;
    y_predict_norm=predict(Mdl,X);

elseif strcmp(stacking_method_label,'SVM')==1
    Mdl=Model_Data;
    y_predict_norm=predict(Mdl,X);
    
elseif strcmp(stacking_method_label,'Random Forest')==1
    Mdl=Model_Data;
    y_predict_norm=predict(Mdl,X);    
    
elseif strcmp(stacking_method_label,'Q-Learning Dynamic Weighting')==1
    Cluster_Center=Model_Data.Cluster_Center;
    combined_weight=Mdl;
    y_predict_norm=QLnearning_predict(X,combined_weight,Cluster_Center);
end

end

function [y_stacking,WUsed]=QLnearning_predict(y_stacking_X_test,W_best,Cluster_Center)
% Assign states to test set based on cluster centers
idxTest = knnsearch(Cluster_Center, y_stacking_X_test);
Ntest = size(y_stacking_X_test,1);
Yhat = zeros(Ntest,1);
WUsed = zeros(Ntest,size(y_stacking_X_test,2));
for i = 1:Ntest
    s = idxTest(i);                     % State of the current sample
    w = W_best(s,:);
    Yhat(i) = y_stacking_X_test(i,:) * w';
    WUsed(i,:) = w;
end
y_stacking = Yhat;
end