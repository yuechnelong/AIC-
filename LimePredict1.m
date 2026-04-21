function yPred = LimePredict1(Mdl,X,symbol,others)
if symbol==1
    yPred= predict(Mdl,X);
elseif symbol==2
    for i = 1 : size(X,1)
        p_test1{i, 1}  = (X(i,:))';
    end
    Model1= Mdl{1,1}; Model2=Mdl{1,2}; Model3=Mdl{1,3};quan_all=Mdl{1,4};
    P_test_y_RF=predict(Model1,X);
    P_test_y_MLP=predict(Model2,X);
    P_test_y_LSTM=predict(Model3,p_test1);
    yPred=quan_all(1)*P_test_y_RF+quan_all(2)*P_test_y_MLP+quan_all(3)*P_test_y_LSTM;

elseif symbol==3
    for i = 1 : size(X,1)
        p_test1{i, 1}  = (X(i,:))';
    end
    cof1=Mdl{2,1};  %=b(2:end)
    cof0=Mdl{2,2};%=b(1);
    % b=[cof0;cof1];
    masklist=Mdl{2,3};% =masklist;
    index_sort_cor1=Mdl{2,4};%=index_sort_cor(1:max_fun);

    Model1= Mdl{1,1};  Model3=Mdl{3,1};quan_all=Mdl{4,1};
    P_test_y_RF=predict(Model1,X);

    % P_test_y_MLP=predict(Model2,X);
    n = size(X,2);  % 想要的数量
    data_biao2 = arrayfun(@(k) sprintf('F%d', k), 1:n, 'UniformOutput', false);
    % data_biao2=[];
    [test_x_feature_label_norm_SR_pre] = generate_SR_Pre(X, data_biao2,masklist);
    test_x_feature_label_norm_SR_pre1=test_x_feature_label_norm_SR_pre(:,index_sort_cor1);
    P_test_y_SR=cof0+test_x_feature_label_norm_SR_pre1*cof1;  %测试集预测结果
    P_test_y_LSTM=predict(Model3,p_test1);
    yPred=quan_all(1)*P_test_y_RF+quan_all(2)*P_test_y_SR+quan_all(3)*P_test_y_LSTM;

elseif symbol==4
    for i = 1 : size(X,1)
        p_test1{i, 1}  = (X(i,:))';
    end
    Model1= Mdl{1,1}; Model2=Mdl{1,2}; Model3=Mdl{1,3};
    Mdl_stacking=Mdl{1,4};stacking_label=Mdl{1,5};

    P_test_y_RF=predict(Model1,X);
    P_test_y_MLP=predict(Model2,X);
    P_test_y_LSTM=predict(Model3,p_test1);
    P_test_y_com=[P_test_y_RF,P_test_y_MLP,P_test_y_LSTM];
    yPred=stacking_predict(Mdl_stacking,P_test_y_com,stacking_label,others);
elseif symbol==5
    for i = 1 : size(X,1)
        p_test1{i, 1}  = (X(i,:))';
    end
    Model1= Mdl{1,1}; Model2=Mdl{1,2}; Model3=Mdl{1,3};
    Mdl_stacking=Mdl{1,4};stacking_label=Mdl{1,5};

    P_test_y_RF=predict(Model1,X);
    P_test_y_BiLSTM=predict(Model2,p_test1);
    P_test_y_iTransLSTM=predict(Model3,p_test1);
    P_test_y_com=[P_test_y_RF,P_test_y_BiLSTM,P_test_y_iTransLSTM];
    yPred=stacking_predict(Mdl_stacking,P_test_y_com,stacking_label,others);
end

end
